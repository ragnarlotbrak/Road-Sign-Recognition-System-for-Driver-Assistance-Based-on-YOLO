"""Export yolov8n.pt to the formats used by PoC-1. Usage: python poc/export_models.py [weights]"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path(sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt")
OUT = Path("models")
OUT.mkdir(exist_ok=True)
VARIANTS = {"640": 640, "416": 416, "384x640": [384, 640]}

for tag, size in VARIANTS.items():
    target = OUT / f"{WEIGHTS.stem}_{tag}_openvino_model"
    if not target.exists():
        shutil.move(YOLO(str(WEIGHTS)).export(format="openvino", imgsz=size), target)
target = OUT / f"{WEIGHTS.stem}_640.onnx"
if not target.exists():
    shutil.move(YOLO(str(WEIGHTS)).export(format="onnx", imgsz=640, simplify=False), target)
print(*sorted(p.name for p in OUT.iterdir()), sep="\n")
