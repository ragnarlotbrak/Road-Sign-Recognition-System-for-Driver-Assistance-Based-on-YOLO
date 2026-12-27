import cv2
import numpy as np
import pytest

from app.domain import TrackedSign


class FakeTracker:
    """Shows one Stop sign in frames 5 to 14. It replaces YOLO so that tests are fast and repeatable."""
    model_path, is_placeholder = "fake", False

    def reset(self):
        self.i = -1

    def track(self, frame):
        self.i += 1
        return [TrackedSign(1, "Stop", 0.9, (10, 10, 40, 40))] if 5 <= self.i < 15 else []


@pytest.fixture
def tracker():
    return FakeTracker()


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "road.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for i in range(20):
        out.write(np.full((96, 160, 3), i * 10, np.uint8))
    out.release()
    return path
