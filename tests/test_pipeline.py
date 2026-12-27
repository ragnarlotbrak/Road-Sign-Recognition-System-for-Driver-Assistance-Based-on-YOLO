import cv2
import pytest

import app.cv_pipeline as cv_pipeline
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


def test_progress_grows_to_the_end(video, tracker):
    shares = []
    process_video(video, tracker, on_progress=shares.append)
    assert len(shares) == 20 and shares == sorted(shares) and shares[-1] == 1.0


def test_large_video_is_saved_smaller(video, tracker, tmp_path, monkeypatch):
    monkeypatch.setattr(cv_pipeline, "MAX_SIDE", 80)
    process_video(video, tracker, tmp_path / "out.mp4")
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert [cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)] == [80, 48, 20]
