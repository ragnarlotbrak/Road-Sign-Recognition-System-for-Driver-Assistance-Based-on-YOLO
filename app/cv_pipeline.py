"""Video file in, warnings and an annotated video out."""
import time
from dataclasses import asdict

import cv2

from app.warning_rules import TrackVotingRules

MAX_SIDE = 1280  # of the saved video. H.264 from Windows needs about 1 bit per pixel, so full HD files would be very large


class InvalidVideo(ValueError):
    """The file cannot be read as a video."""


def _draw(frame, signs):
    for s in signs:
        x1, y1, x2, y2 = s.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"{s.label} #{s.track_id}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def _open_writer(path, fps, size):
    """Browsers play H.264. OpenCV can write it with the Media Foundation of Windows. On other systems MPEG-4 is written,
    which most browsers cannot play, so the page offers it as a download."""
    for backend, code in ((cv2.CAP_MSMF, "H264"), (cv2.CAP_FFMPEG, "mp4v")):
        out = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*code), fps, size)
        if out.isOpened():
            return out
    raise RuntimeError("OpenCV cannot write a video on this computer.")


def process_video(input_path, tracker, output_path=None, rules=None, on_progress=None):
    """Run the whole chain on one video. Without output_path nothing is drawn or saved (used for NFR-03).

    on_progress is called after every frame with the processed share of the video, from 0 to 1.
    """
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
        scale = min(1, MAX_SIDE / max(frame.shape[:2]))
        size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
        out = _open_writer(output_path, fps, size)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)  # can be missing or wrong in some files, so it is only used for the progress
    warnings, frames, start = [], 0, time.perf_counter()
    try:
        while ok:
            signs = tracker.track(frame)
            warnings += rules.update(frames / fps, signs)
            if out is not None:
                _draw(frame, signs)
                # INTER_AREA took 9 ms for a full HD frame, a fifth of the whole time. INTER_LINEAR takes about 1 ms.
                out.write(frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR))
            frames += 1
            if on_progress and total > 0:
                on_progress(min(frames / total, 1.0))
            ok, frame = cap.read()
        warnings += rules.finish(frames / fps)
    finally:
        cap.release()
        if out is not None:
            out.release()
    return {"frames": frames, "video_s": round(frames / fps, 2), "processing_s": round(time.perf_counter() - start, 2),
            "warnings": [asdict(w) for w in warnings]}
