"""YOLO detector with ByteTrack. The only module that knows about Ultralytics and OpenVINO."""
import os
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from app.domain import TrackedSign
from app.signs import to_sign

# Input shape for 16:9 video, see docs/adr/ADR-001. An exported model accepts only the shape it was exported with.
INPUT_SHAPE = [384, 640]
MODEL_CANDIDATES = ("models/best_384x640_openvino_model", "models/best.pt",
                    "models/yolov8n_384x640_openvino_model", "yolov8n.pt")


def find_model():
    """RSR_MODEL if set, otherwise the first candidate that exists. Road sign weights win over the COCO placeholder."""
    configured = os.environ.get("RSR_MODEL")
    if configured:
        return configured
    return next((m for m in MODEL_CANDIDATES if Path(m).exists()), "yolov8n.pt")


class YoloSignTracker:
    def __init__(self, model_path=None, confidence=0.25):
        self.model_path = model_path or find_model()
        self.confidence = confidence
        self._device = "intel:cpu" if "openvino" in self.model_path else "cpu"
        self.reset()

    @property
    def is_placeholder(self):
        """True while the model is not trained on our 20 classes."""
        return "Speed Limit 60" not in self._model.names.values()

    def reset(self):
        """Load the model again so that track ids and tracker state never pass from one video to the next."""
        self._model = YOLO(self.model_path, task="detect")
        self._classes = [i for i, name in self._model.names.items() if to_sign(name)]
        self.track(np.zeros((720, 1280, 3), np.uint8))  # compiles the model before the first real frame
        if "openvino" in self.model_path:
            # Ultralytics pre and post processing uses PyTorch. Its thread pool competes with OpenVINO for the same
            # cores (docs/poc/protocol.md, amendment 1). The first call above resets the number, so it is set here.
            torch.set_num_threads(1)

    def track(self, frame):
        boxes = self._model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=INPUT_SHAPE, conf=self.confidence,
                                  classes=self._classes, device=self._device, verbose=False)[0].boxes
        if boxes.id is None:
            return []
        return [TrackedSign(int(i), to_sign(self._model.names[int(c)]), float(p), tuple(map(int, xyxy)))
                for i, c, p, xyxy in zip(boxes.id.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())]
