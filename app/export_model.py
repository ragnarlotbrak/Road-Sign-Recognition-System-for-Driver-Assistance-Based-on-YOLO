"""Export the detector to OpenVINO. It is the input of poc/quantize_model.py and is used for comparisons.

The API does not need it, because the faster INT8 model is in the repository.

Usage: python -m app.export_model [height width]
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

from app.detector import INPUT_SHAPE, WEIGHTS


def export(shape):
    target = Path("models") / f"best_{shape[0]}x{shape[1]}_openvino_model"
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        shutil.move(YOLO(WEIGHTS).export(format="openvino", imgsz=shape), target)
    return target


if __name__ == "__main__":
    print(export([int(v) for v in sys.argv[1:3]] or INPUT_SHAPE))
