"""YOLO detector with ByteTrack and the speed reader. The only module that knows about Ultralytics and OpenVINO."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from app.domain import TrackedSign
from app.signs import NAMES, SPEED_LIMIT, to_sign
from app.speed_reader import SpeedReader

# The detector was trained and tested with 960 px, which is 544x960 for 16:9 video (docs/adr/ADR-004.md).
INPUT_SHAPE = [544, 960]
WEIGHTS = "rtsd_yolo11s/models/best.pt"
CPU_MODEL = "rtsd_yolo11s/models/best_544x960_int8_openvino_model"  # made by poc/quantize_model.py
SPEED_MODEL = "rtsd_yolo11s/models/speed_cls.pt"

# ByteTrack settings of Ultralytics (bytetrack.yaml), except fuse_score. See SignLinker.
TRACKER = SimpleNamespace(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30,
                          match_thresh=0.8, fuse_score=False)


def find_model():
    """RSR_MODEL if set, otherwise the fastest model for this computer (docs/adr/ADR-005.md)."""
    return os.environ.get("RSR_MODEL") or (WEIGHTS if torch.cuda.is_available() else CPU_MODEL)


def find_device(model_path):
    """OpenVINO models run on the CPU. PyTorch weights run on an NVIDIA card if PyTorch was installed with CUDA."""
    if "openvino" in model_path:
        return "intel:cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def input_shape(model_path):
    """An exported model accepts only the shape it was exported with, so the shape is read from its metadata."""
    metadata = Path(model_path) / "metadata.yaml"
    return yaml.safe_load(metadata.read_text(encoding="utf-8"))["imgsz"] if metadata.exists() else INPUT_SHAPE


class SignLinker:
    """Gives the same number to the same sign in the next frame (FR-04).

    ByteTrack compares how much the boxes of two frames overlap. A sign is small and moves fast near the edge of the
    frame, so its boxes hardly overlap and each frame looked like a new sign. The boxes are therefore made larger for
    the comparison only (docs/adr/ADR-004.md).
    """

    def __init__(self, scale=2.0):
        self.scale = scale
        self._tracker = BYTETracker(TRACKER)
        self._tracker.reset_id()

    def link(self, detections, frame_shape):
        """detections: rows of x1, y1, x2, y2, confidence, class. Returns [(track id, row number)]."""
        larger = detections.copy()
        centre, half = (detections[:, :2] + detections[:, 2:4]) / 2, (detections[:, 2:4] - detections[:, :2]) / 2
        larger[:, :2], larger[:, 2:4] = centre - half * self.scale, centre + half * self.scale
        return [(int(row[4]), int(row[7])) for row in self._tracker.update(Boxes(larger, frame_shape))]


class YoloSignTracker:
    def __init__(self, model_path=None, speed_model=SPEED_MODEL):
        self.model_path = model_path or find_model()
        self.input_shape = input_shape(self.model_path)
        self.device = find_device(self.model_path)
        self._speed_device = "cpu" if self.device == "intel:cpu" else self.device
        self._speed_model = YOLO(speed_model, task="classify")
        self._reader = SpeedReader(self._classify, [int(v) for v in self._speed_model.names.values()])
        self._model = YOLO(self.model_path, task="detect")
        self._classes = [i for i, name in self._model.names.items() if to_sign(name)]
        if not self._classes:
            raise ValueError(f"{self.model_path} has no class that is listed in app/signs.py")
        self._detect(np.zeros((720, 1280, 3), np.uint8))  # compiles the models before the first real frame
        self._classify([np.zeros((96, 96, 3), np.uint8)])
        if "openvino" in self.model_path:
            # Ultralytics pre and post processing uses PyTorch. Its thread pool competes with OpenVINO for the same
            # cores (docs/poc/protocol.md, amendment 1). The first calls above reset the number, so it is set here.
            torch.set_num_threads(1)
        self.reset()

    @property
    def is_placeholder(self):
        """True if the model does not have the 20 project classes, for example the standard COCO weights."""
        return not set(NAMES) <= set(self._model.names.values())

    def reset(self):
        """Start a new video. Track ids and numbers never pass from one video to the next."""
        self._linker = SignLinker()
        self._reader.reset()

    def _classify(self, crops):
        return [r.probs.data.cpu().numpy() for r in self._speed_model.predict(crops, device=self._speed_device, verbose=False)]

    def _detect(self, frame):
        # The threshold is low on purpose: ByteTrack uses weak boxes to keep a sign that it already follows.
        # TrackVotingRules decides which tracks are certain enough for a warning.
        return self._model.predict(frame, imgsz=self.input_shape, conf=0.1, iou=0.6, agnostic_nms=True, classes=self._classes,
                                   device=self.device, verbose=False)[0].boxes.data.cpu().numpy()

    def track(self, frame):
        rows = self._detect(frame)
        found = [(track_id, to_sign(self._model.names[int(rows[i][5])]), float(rows[i][4]), tuple(map(int, rows[i][:4])))
                 for track_id, i in self._linker.link(rows, frame.shape[:2])]
        speeds = self._reader.read(frame, {i: box for i, sign, _, box in found if sign == SPEED_LIMIT})
        return [TrackedSign(i, sign, p, box, speeds.get(i)) for i, sign, p, box in found]
