"""Speed and accuracy of the YOLO11s detector on the CPU for every option in ADR-004 and ADR-005.

Usage: python -m poc.check_yolo11s speed A path/to/dashcam.mp4
       python -m poc.check_yolo11s accuracy A            (needs python src/data/download_rtsd_test.py)
One configuration per process, because the number of PyTorch threads differs. Results: docs/poc/yolo11s_*.json
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, nms
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class

from app.detector import CPU_MODEL, WEIGHTS

CONFIGS = {
    "A": ("PyTorch 544x960", WEIGHTS, [544, 960]),
    "B": ("OpenVINO 544x960", "models/best_544x960_openvino_model", [544, 960]),
    "C": ("OpenVINO 384x640", "models/best_384x640_openvino_model", [384, 640]),
    "D": ("OpenVINO INT8 544x960", CPU_MODEL, [544, 960]),
    "E": ("PyTorch CUDA 544x960", WEIGHTS, [544, 960]),  # needs PyTorch with CUDA
}
DATA, THRESHOLD = Path("data/rtsd_test"), 0.35  # threshold from rtsd_yolo11s/results/results.csv


def load(label, path, shape):
    model, device = YOLO(path, task="detect"), "cuda:0" if "CUDA" in label else "intel:cpu" if "openvino" in path else "cpu"

    def predict(frame, **options):
        return model.predict(frame, imgsz=shape, device=device, verbose=False, **options)[0].boxes

    predict(np.zeros((720, 1280, 3), np.uint8))
    if "openvino" in path:
        torch.set_num_threads(1)  # docs/poc/protocol.md, amendment 1
    return predict


def speed(predict, video, frames=199, runs=3):
    cap = cv2.VideoCapture(video)
    images = []
    for i in np.linspace(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1, frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, image = cap.read()
        if ok:
            images.append(image)
    for image in images[:20]:
        predict(image)
    means = []
    for _ in range(runs):
        start = time.perf_counter()
        for image in images:
            predict(image, conf=0.1, iou=0.6, agnostic_nms=True)
        means.append(round((time.perf_counter() - start) * 1000 / len(images), 1))
    return {"frames": len(images), "mean_ms_per_run": means, "fps": round(1000 / float(np.mean(means)), 1)}


def accuracy(predict):
    """mAP with the matching code and the settings of Ultralytics val, and the share of signs found and named correctly."""
    levels = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    stats, correct, shown, truth = [], 0, 0, 0
    files = sorted((DATA / "images" / "test").glob("*.jpg"))
    for file in files:
        image = cv2.imread(str(file))
        h, w = image.shape[:2]
        rows = [list(map(float, x.split())) for x in (DATA / "labels" / "test" / f"{file.stem}.txt").read_text().splitlines()]
        gt = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)
        xy, wh = gt[:, 1:3] * torch.tensor([w, h]), gt[:, 3:5] * torch.tensor([w, h])
        gt_box, gt_cls = torch.cat([xy - wh / 2, xy + wh / 2], 1), gt[:, 0]
        b = predict(image, conf=0.001, iou=0.7, max_det=300)
        box, cls, conf = b.xyxy.cpu(), b.cls.cpu(), b.conf.cpu()
        tp = np.zeros((len(cls), 10), bool)
        if len(gt) and len(cls):
            tp = BaseValidator.match_predictions(levels, cls, gt_cls, box_iou(gt_box, box)).cpu().numpy()
        stats.append((tp, conf.numpy(), cls.numpy(), gt_cls.numpy()))

        keep = nms(box, conf, 0.6)  # one box per place, as in the application
        keep = keep[conf[keep] >= THRESHOLD]
        shown, truth = shown + len(keep), truth + len(gt)
        if len(gt) and len(keep):
            iou, used_gt, used = box_iou(gt_box, box[keep]), set(), set()
            for i, j in sorted(zip(*np.where(iou.numpy() >= 0.5)), key=lambda ij: -iou[ij[0], ij[1]].item()):
                if i not in used_gt and j not in used:
                    used_gt.add(i)
                    used.add(j)
                    correct += int(gt_cls[i] == cls[keep[j]])
    ap = ap_per_class(*[np.concatenate(x) for x in zip(*stats)])[5]
    return {"frames": len(files), "signs": truth, "mAP50": round(float(ap[:, 0].mean()), 4),
            "mAP50_95": round(float(ap.mean()), 4), "recognised": round(correct / truth, 4),
            "precision": round(correct / shown, 4)}


if __name__ == "__main__":
    mode, key = sys.argv[1:3]
    label, path, shape = CONFIGS[key]
    result = speed(load(label, path, shape), sys.argv[3]) if mode == "speed" else accuracy(load(label, path, shape))
    target = Path(f"docs/poc/yolo11s_{mode}.json")
    report = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    report[key] = {"label": label, "date": time.strftime("%Y-%m-%d %H:%M"), **result}
    target.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    print(key, report[key])
