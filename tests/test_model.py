"""Checks with the real model. They are skipped when the exported model is not present."""
from pathlib import Path

import numpy as np
import pytest

from app.signs import SIGNS, to_sign

OV = "models/yolov8n_384x640_openvino_model"
needs_model = pytest.mark.skipif(not Path(OV).exists(), reason="run python poc/export_models.py first")


def test_class_mapping():
    assert len(SIGNS) == 20
    assert to_sign("Speed Limit 60") == "Speed Limit 60"
    assert to_sign("stop sign") == "Stop"
    assert to_sign("person") is None


@needs_model
def test_openvino_agrees_with_pytorch():
    import cv2
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS
    frame = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (1280, 720))
    a = YOLO("yolov8n.pt").predict(frame, imgsz=[384, 640], device="cpu", verbose=False)[0].boxes
    b = YOLO(OV, task="detect").predict(frame, imgsz=[384, 640], device="intel:cpu", verbose=False)[0].boxes
    assert len(a) == len(b) > 0
    assert a.cls.tolist() == b.cls.tolist()
    np.testing.assert_allclose(a.xyxy.numpy(), b.xyxy.numpy(), atol=2)


@needs_model
def test_tracker_runs_on_real_model():
    from app.detector import YoloSignTracker
    tracker = YoloSignTracker(OV)
    assert tracker.is_placeholder
    assert tracker.track(np.zeros((720, 1280, 3), np.uint8)) == []


@needs_model
def test_pytorch_threads_do_not_compete_with_openvino():
    """Regression: Ultralytics resets the thread count on its first call, which cost about 40% of the speed."""
    import torch

    from app.detector import YoloSignTracker
    tracker = YoloSignTracker(OV)
    tracker.track(np.zeros((720, 1280, 3), np.uint8))
    assert torch.get_num_threads() == 1


@needs_model
def test_demo_video_gives_one_stop_warning(tmp_path):
    """AT-01 with the real model on the synthetic smoke-test video."""
    import subprocess
    import sys

    from app.cv_pipeline import process_video
    from app.detector import YoloSignTracker
    demo = tmp_path / "demo.mp4"
    subprocess.run([sys.executable, "poc/make_demo_video.py", str(demo)], check=True)
    warnings = process_video(demo, YoloSignTracker(OV))["warnings"]
    assert [w["sign"] for w in warnings] == ["Stop"]
    assert 2.0 <= warnings[0]["time_s"] <= 6.0
