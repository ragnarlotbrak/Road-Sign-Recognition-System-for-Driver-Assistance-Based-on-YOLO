import cv2
import numpy as np
import pytest

from app.cv_pipeline import process_video_real


def test_image(tmp_path):
    cv2.imwrite(str(tmp_path / "in.jpg"), np.zeros((360, 640, 3), np.uint8))
    stats = process_video_real(str(tmp_path / "in.jpg"), str(tmp_path / "out.jpg"))
    assert stats["signs"] == []
    assert (tmp_path / "out.jpg").exists()


def test_video(tmp_path):
    video = cv2.VideoWriter(str(tmp_path / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(5):
        video.write(np.zeros((360, 640, 3), np.uint8))
    video.release()
    stats = process_video_real(str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"))
    assert stats["frames_processed"] == 5


@pytest.mark.parametrize("name", ["broken.jpg", "broken.mp4"])
def test_broken_file(tmp_path, name):
    (tmp_path / name).write_bytes(b"not a picture")
    with pytest.raises(ValueError):
        process_video_real(str(tmp_path / name), str(tmp_path / ("out_" + name)))
