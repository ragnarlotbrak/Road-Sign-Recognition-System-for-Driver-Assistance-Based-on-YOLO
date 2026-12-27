"""Checks with the real models. Both are in the repository, so nothing is skipped."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from app.cv_pipeline import process_video
from app.detector import CPU_MODEL, INPUT_SHAPE, WEIGHTS, YoloSignTracker, find_device, find_model, input_shape
from app.signs import NAMES, to_sign


@pytest.fixture(scope="module", params=[WEIGHTS, CPU_MODEL])
def real_tracker(request):
    return YoloSignTracker(request.param)


def demo_video(folder, sign):
    path = folder / "demo.mp4"
    subprocess.run([sys.executable, "poc/make_demo_video.py", str(path), sign, "10"], check=True)
    return path


def test_class_mapping():
    trained = yaml.safe_load(Path("rtsd_yolo11s/results/data.yaml").read_text())["names"].values()
    assert list(NAMES) == list(trained) and len(set(NAMES.values())) == 20
    assert to_sign("speed_limit") == "Speed Limit"
    assert to_sign("stop sign") == "Stop"
    assert to_sign("person") is None


def test_real_model_has_all_project_classes(real_tracker):
    """Regression: with other class names the application started without an error and found nothing."""
    assert len(real_tracker._classes) == 20
    assert not real_tracker.is_placeholder


def test_empty_frame_gives_no_signs(real_tracker):
    assert real_tracker.track(np.zeros((720, 1280, 3), np.uint8)) == []


@pytest.mark.parametrize("drawn, expected", [("STOP", "Stop"), ("40", "Speed Limit 40")])
def test_demo_video_gives_one_warning(real_tracker, tmp_path, drawn, expected):
    """AT-01 with the real model on a drawn sign."""
    warnings = process_video(demo_video(tmp_path, drawn), real_tracker)["warnings"]
    assert [w["sign"] for w in warnings] == [expected]
    assert 2.0 <= warnings[0]["time_s"] <= 6.0


def test_coco_weights_are_a_placeholder():
    assert YoloSignTracker("yolov8n.pt").is_placeholder


def test_model_without_our_classes_is_refused(monkeypatch):
    monkeypatch.setattr("app.detector.to_sign", lambda name: None)
    with pytest.raises(ValueError, match="no class"):
        YoloSignTracker(WEIGHTS)


def test_model_and_device_fit_the_computer(monkeypatch):
    monkeypatch.delenv("RSR_MODEL", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert (find_model(), find_device(find_model())) == (CPU_MODEL, "intel:cpu")
    assert find_device(WEIGHTS) == "cpu"
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert (find_model(), find_device(find_model())) == (WEIGHTS, "cuda:0")
    monkeypatch.setenv("RSR_MODEL", "other.pt")
    assert find_model() == "other.pt"


def test_int8_model_agrees_with_pytorch():
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS
    assert input_shape(CPU_MODEL) == INPUT_SHAPE
    frame = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (1280, 720))
    cv2.circle(frame, (1000, 200), 40, (40, 40, 200), -1)
    cv2.rectangle(frame, (972, 192), (1028, 208), (255, 255, 255), -1)  # a drawn "no entry" sign
    a = YOLO(WEIGHTS).predict(frame, imgsz=INPUT_SHAPE, device="cpu", verbose=False)[0].boxes
    b = YOLO(CPU_MODEL, task="detect").predict(frame, imgsz=INPUT_SHAPE, device="intel:cpu", verbose=False)[0].boxes
    assert len(a) == len(b) > 0
    assert a.cls.tolist() == b.cls.tolist()
    np.testing.assert_allclose(a.xyxy.numpy(), b.xyxy.numpy(), atol=3)


def test_pytorch_threads_do_not_compete_with_openvino():
    """Regression: Ultralytics resets the thread count on its first call, which cost about 40% of the speed."""
    import torch
    tracker = YoloSignTracker(CPU_MODEL)
    tracker.track(np.zeros((720, 1280, 3), np.uint8))
    assert torch.get_num_threads() == 1
