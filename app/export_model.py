"""Export the detector to OpenVINO, which is faster on the CPU. The API uses the 544x960 export if it exists.

Usage: python -m app.export_model [height width]
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

from app.detector import INPUT_SHAPE

WEIGHTS = "rtsd_yolo11s/models/best.pt"


def export(shape):
    target = Path("models") / f"best_{shape[0]}x{shape[1]}_openvino_model"
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        shutil.move(YOLO(WEIGHTS).export(format="openvino", imgsz=shape), target)
    return target


if __name__ == "__main__":
    print(export([int(v) for v in sys.argv[1:3]] or INPUT_SHAPE))
