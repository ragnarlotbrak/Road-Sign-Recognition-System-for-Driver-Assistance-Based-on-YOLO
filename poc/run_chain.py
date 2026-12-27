"""Whole chain on one video without saving it (NFR-03), with both warning rules on the same detections.

Usage: python -m poc.run_chain video.mp4 [output.json]
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from app.cv_pipeline import process_video
from app.detector import YoloSignTracker
from app.warning_rules import FrameByFrameRules, TrackVotingRules


class BothRules:
    """Runs the baseline next to the project rules, so that both see exactly the same input."""

    def __init__(self):
        self.project, self.baseline = TrackVotingRules(), FrameByFrameRules()
        self.baseline_warnings, self.detections = [], 0

    def update(self, time_s, signs):
        self.detections += len(signs)
        self.baseline_warnings += self.baseline.update(time_s, signs)
        return self.project.update(time_s, signs)

    def finish(self, time_s):
        return self.project.finish(time_s)


if __name__ == "__main__":
    tracker, rules = YoloSignTracker(), BothRules()
    result = process_video(sys.argv[1], tracker, rules=rules)
    report = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": tracker.model_path,
              "placeholder_model": tracker.is_placeholder, "chain_fps": round(result["frames"] / result["processing_s"], 1),
              "sign_detections": rules.detections, **result,
              "baseline_warnings": [asdict(w) for w in rules.baseline_warnings]}
    text = json.dumps(report, indent=1)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text, encoding="utf-8")
