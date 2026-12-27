"""PoC-1: speed and agreement of CPU runtimes. The protocol is in docs/poc/protocol.md.

Usage: python poc/benchmark.py path/to/dashcam.mp4
"""
import hashlib
import json
import multiprocessing as mp
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import openvino
import torch
import ultralytics
from ultralytics import YOLO

CONF, IOU, N_FRAMES, WARMUP, RUNS = 0.25, 0.7, 200, 50, 3
CONFIGS = {  # id: (label, model, input size, frames)
    "A": ("PyTorch 640x640", "yolov8n.pt", 640, "square"),
    "B": ("ONNX Runtime 640x640", "models/yolov8n_640.onnx", 640, "square"),
    "C": ("OpenVINO 640x640", "models/yolov8n_640_openvino_model", 640, "square"),
    "D": ("OpenVINO 416x416", "models/yolov8n_416_openvino_model", 416, "square"),
    "E": ("PyTorch 384x640", "yolov8n.pt", [384, 640], "wide"),
    "F": ("OpenVINO 384x640", "models/yolov8n_384x640_openvino_model", [384, 640], "wide"),
}
PAIRS = [("A", "B"), ("A", "C"), ("A", "D"), ("E", "F")]


def device_for(model_path):
    """OpenVINO's default is AUTO, which may pick the Intel GPU, so the CPU is named explicitly."""
    return "intel:cpu" if "openvino" in model_path else "cpu"


def load_frames(video):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(np.linspace(0, total - 1, N_FRAMES).astype(int).tolist())
    frames = []
    for i in range(total):
        if not cap.grab():
            break
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
    info = dict(frames=total, fps=cap.get(cv2.CAP_PROP_FPS), width=frames[0].shape[1], height=frames[0].shape[0],
                sampled=len(frames), sha256=hashlib.sha256(Path(video).read_bytes()).hexdigest())
    cap.release()
    return frames, info


def iou_matrix(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def matched(src, ref, thr=0.90):
    """How many detections of src have a same-class detection in ref with IoU >= thr."""
    hits = total = 0
    for (box_s, cls_s), (box_r, cls_r) in zip(src, ref):
        total += len(box_s)
        if len(box_s) and len(box_r):
            ok = (iou_matrix(box_s, box_r) >= thr) & (cls_s[:, None] == cls_r[None])
            hits += int(ok.any(1).sum())
    return hits, total


def worker(cid, folder, pipe):
    """One configuration in its own process. Runs are started one at a time by main()."""
    _, path, size, kind = CONFIGS[cid]
    frames = np.load(Path(folder) / f"{kind}.npy", mmap_mode="r")
    model = YOLO(path, task="detect")

    def predict(frame):
        return model.predict(frame, imgsz=size, conf=CONF, iou=IOU, device=device_for(path), verbose=False)[0]

    predict(np.array(frames[0]))  # Ultralytics sets the number of threads here, so it is changed after this call
    if not path.endswith(".pt"):
        torch.set_num_threads(1)
    pipe.send(torch.get_num_threads())
    while pipe.recv() == "run":
        for i in range(WARMUP):
            predict(np.array(frames[i]))
        lat, res = [], []
        for i in range(len(frames)):
            frame = np.array(frames[i])  # in memory before the clock starts
            t0 = time.perf_counter()
            r = predict(frame)
            lat.append((time.perf_counter() - t0) * 1000)
            res.append((r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
        pipe.send((lat, res))


def main(video):
    wide, info = load_frames(video)
    runs, dets, threads = {k: [] for k in CONFIGS}, {}, {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        np.save(Path(folder) / "wide.npy", np.stack(wide))
        np.save(Path(folder) / "square.npy", np.stack([cv2.resize(f, (416, 416)) for f in wide]))
        pipes, procs = {}, []
        for cid in CONFIGS:
            pipes[cid], child = mp.Pipe()
            procs.append(mp.Process(target=worker, args=(cid, folder, child), daemon=True))
            procs[-1].start()
        for cid in CONFIGS:
            threads[cid] = pipes[cid].recv()
        for run in range(RUNS):
            for cid, (label, _, _, _) in CONFIGS.items():
                pipes[cid].send("run")
                lat, dets[cid] = pipes[cid].recv()
                runs[cid].append(dict(mean_ms=statistics.mean(lat), sd_ms=statistics.stdev(lat),
                                      p95_ms=float(np.percentile(lat, 95)), fps=1000 / statistics.mean(lat)))
                print(run + 1, cid, label, {k: round(v, 1) for k, v in runs[cid][-1].items()}, flush=True)
        for cid, proc in zip(CONFIGS, procs):
            pipes[cid].send("stop")
            proc.join()

    speed = {}
    for cid, (label, _, _, _) in CONFIGS.items():
        mean = statistics.mean(r["mean_ms"] for r in runs[cid])
        speed[cid] = dict(label=label, torch_threads=threads[cid], runs=runs[cid], mean_ms=mean, fps=1000 / mean,
                          worst_run_ms=max(r["mean_ms"] for r in runs[cid]),
                          passes_speed=all(r["mean_ms"] <= 33.3 for r in runs[cid]))
    agreement = {}
    for ref, new in PAIRS:
        h1, n1 = matched(dets[ref], dets[new])
        h2, n2 = matched(dets[new], dets[ref])
        agreement[f"{ref}-{new}"] = dict(reference_found=h1, reference_total=n1, new_confirmed=h2, new_total=n2,
                                         share_reference=h1 / n1 if n1 else None, share_new=h2 / n2 if n2 else None)
    result = dict(date=time.strftime("%Y-%m-%d %H:%M"), cpu=platform.processor(),
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                ultralytics=ultralytics.__version__, openvino=openvino.__version__),
                  video=info, speed=speed, agreement=agreement)
    Path("docs/poc/results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(agreement, indent=1))
    for cid, s in speed.items():
        print(cid, s["label"], round(s["mean_ms"], 1), "ms", round(s["fps"], 1), "FPS", "PASS" if s["passes_speed"] else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
