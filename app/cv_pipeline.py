"""Video file in, warnings and an annotated video out."""
import time
from dataclasses import asdict

import cv2

from app.warning_rules import TrackVotingRules


class InvalidVideo(ValueError):
    """The file cannot be read as a video."""


def _draw(frame, signs):
    for s in signs:
        x1, y1, x2, y2 = s.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"{s.label} #{s.track_id}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def process_video(input_path, tracker, output_path=None, rules=None):
    """Run the whole chain on one video. Without output_path nothing is drawn or saved (used for NFR-03)."""
    rules = rules or TrackVotingRules()
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    if not ok or not fps or fps <= 0:
        cap.release()
        raise InvalidVideo("The file is damaged or is not a video.")
    tracker.reset()
    out = None
    if output_path:
        size = (frame.shape[1], frame.shape[0])
        out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    warnings, frames, start = [], 0, time.perf_counter()
    try:
        while ok:
            signs = tracker.track(frame)
            warnings += rules.update(frames / fps, signs)
            if out is not None:
                _draw(frame, signs)
                out.write(frame)
            frames += 1
            ok, frame = cap.read()
        warnings += rules.finish(frames / fps)
    finally:
        cap.release()
        if out is not None:
            out.release()
    return {"frames": frames, "video_s": round(frames / fps, 2), "processing_s": round(time.perf_counter() - start, 2),
            "warnings": [asdict(w) for w in warnings]}
