import cv2
import pytest

from app.cv_pipeline import InvalidVideo, process_video


def test_video_to_warning(video, tracker, tmp_path):
    out = tmp_path / "out.mp4"
    r = process_video(video, tracker, out)
    assert r["frames"] == 20
    assert [(w["sign"], w["first_seen_s"], w["time_s"]) for w in r["warnings"]] == [("Stop", 0.5, 0.7)]
    assert int(cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT)) == 20


def test_second_video_starts_clean(video, tracker):
    assert process_video(video, tracker)["warnings"] == process_video(video, tracker)["warnings"]


def test_damaged_file(tmp_path, tracker):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video" * 100)
    with pytest.raises(InvalidVideo):
        process_video(bad, tracker)
