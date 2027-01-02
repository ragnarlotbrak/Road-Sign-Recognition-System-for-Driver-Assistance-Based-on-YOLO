"""RSR-36: exports the detectors and the speed reader to TFLite for the phone. Run from the root of the repository.

pip install ultralytics==8.4.260 litert-torch==0.12.0 ai-edge-litert==2.5.0
python mobile_models/export_models.py
"""
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO

OUT = Path(__file__).parent
MODELS = [  # weights, name, input height and width
    ("rtsd_yolo11n/models/yolo11n_960.pt", "yolo11n_960", [544, 960]),
    ("rtsd_yolo11n/models/yolo11n_640.pt", "yolo11n_640", [384, 640]),
    ("rtsd_yolo11s/models/best.pt", "yolo11s_960", [544, 960]),
    ("rtsd_yolo11s/models/speed_cls.pt", "speed_cls", [96, 96]),
]

for weights, name, (h, w) in MODELS:
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / f"{name}.pt"
        shutil.copy(weights, copy)
        target = OUT / f"{name}_{h}x{w}.tflite"
        shutil.move(YOLO(copy).export(format="litert", imgsz=[h, w], device="cpu"), target)
        print(target)
