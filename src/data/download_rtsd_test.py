#!/usr/bin/env python3
"""
download_rtsd_test.py - get only the TEST part of RTSD (1,799 frames, about 200 MB, instead of 18.7 GB).

The application does not need the dataset. It is needed to measure the accuracy again after a change of the frame
size or of the model format (NFR-02). The list of frames is rtsd_yolo11s/results/dataset_manifest.csv, the labels are built with
the same rules as in rtsd_yolo11s/notebooks/RoadSign_KZ_Kaggle.ipynb and compared with class_table.csv.

The download can be stopped and started again. Kaggle limits the number of requests, so it takes about 10 minutes.

RTSD has no stated licence on Kaggle: do not publish the images and do not add them to Git.

Usage: python src/data/download_rtsd_test.py [output folder, default data/rtsd_test]
       python src/data/download_rtsd_test.py --calibration     300 validation frames for poc/quantize_model.py
"""
import collections
import csv
import io
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

URL = "https://www.kaggle.com/api/v1/datasets/download/watchman/rtsd-dataset/"
SESSION = requests.Session()  # one connection for many files
RESULTS = Path(__file__).resolve().parents[2] / "rtsd_yolo11s" / "results"
CODES = {  # RTSD sign codes of each class, copied from the training notebook
    "speed_limit": ["3_24"], "stop": ["2_5"], "give_way": ["2_4"], "main_road": ["2_1"],
    "pedestrian_crossing": ["5_19_1", "5_19_2"], "no_entry": ["3_1"], "children": ["1_23"], "no_overtaking": ["3_20"],
    "crosswalk_ahead": ["1_22"], "speed_bump_ahead": ["1_17"], "roadworks": ["1_25"],
    "side_road": ["2_3", "2_3_1", "2_3_2", "2_3_3", "2_3_4", "2_3_5", "2_3_6", "2_3_7"],
    "dangerous_curve": ["1_11", "1_11_1", "1_11_2", "1_12", "1_12_1", "1_12_2"], "no_stopping": ["3_27"],
    "no_parking": ["3_28"], "end_of_limit": ["3_25", "3_31"], "obstacle_bypass": ["4_2_1", "4_2_2", "4_2_3"],
    "go_straight": ["4_1_1"], "bus_stop": ["5_16"], "parking": ["6_4"],
}


def fetch(path, tries=8):
    for attempt in range(tries):
        try:
            r = SESSION.get(URL + path.replace("/", "%2F"), timeout=60)
            if r.status_code == 429:  # too many requests: wait as long as Kaggle asks
                wait = r.headers.get("Retry-After", "")
                time.sleep(int(wait) if wait.isdigit() else 30)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_json(name):
    """Kaggle sends large files as a zip archive with one file inside."""
    data = fetch(name)
    if data[:2] == b"PK":
        archive = zipfile.ZipFile(io.BytesIO(data))
        data = archive.read(archive.namelist()[0])
    return json.loads(data)


def read_boxes(wanted, class_ids):
    """-> {file: (width, height, set of (class id, x, y, w, h))} for the wanted files."""
    code_of = {}
    for k, v in fetch_json("label_map.json").items():
        code, number = (v, k) if str(k).isdigit() else (k, v)
        code_of[int(number)] = str(code)
    name_of = {code: name for name, codes in CODES.items() for code in codes}
    frames = {}
    for source in ("train_anno.json", "val_anno.json"):
        coco = fetch_json(source)
        images = {}
        for im in coco["images"]:
            file = Path(im["file_name"]).name
            if file in wanted:
                images[im["id"]] = file
                frames.setdefault(file, (im["width"], im["height"], set()))
        for a in coco["annotations"]:
            file, (x, y, w, h) = images.get(a["image_id"]), a["bbox"]
            code = re.sub(r"_[nr]\d.*$", "", code_of[a["category_id"]].replace(".", "_"))
            if file and code in name_of and w > 1 and h > 1:
                frames[file][2].add((class_ids[name_of[code]], x, y, w, h))
    return frames


def save_frames(files, folder):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (folder / f).exists()]

    def save(file):
        data = fetch(f"rtsd-frames/rtsd-frames/{file}")
        if data[:2] != b"\xff\xd8":
            raise ValueError(f"{file} is not a JPEG")
        part = folder / f"{file}.part"
        part.write_bytes(data)
        part.rename(folder / file)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(save, todo), 1):
            if i % 300 == 0:
                print(f"{i} of {len(todo)} frames", flush=True)


def files_of(split):
    with open(RESULTS / "dataset_manifest.csv", encoding="utf-8-sig") as f:
        return sorted(row["file"] for row in csv.DictReader(f) if row["split"] == split)


def calibration(folder=Path("data/rtsd_calib"), number=300):
    """Validation frames for poc/quantize_model.py, spread evenly over the whole split."""
    files = files_of("val")
    save_frames(files[::len(files) // number][:number], folder)
    print(f"done: {len(list(folder.glob('*.jpg')))} frames in {folder}")


def main(out):
    names = yaml.safe_load((RESULTS / "data.yaml").read_text())["names"]
    files = files_of("test")
    images, labels = out / "images" / "test", out / "labels" / "test"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    frames = read_boxes(set(files), {name: i for i, name in names.items()})
    counts = collections.Counter()
    for file in files:
        W, H, boxes = frames[file]
        lines = []
        for c, x, y, w, h in sorted(boxes):
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x2 - x1 > 1 and y2 - y1 > 1:
                lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                counts[names[c]] += 1
        (labels / f"{Path(file).stem}.txt").write_text("\n".join(lines))
    with open(RESULTS / "class_table.csv", encoding="utf-8-sig") as f:
        expected = {row[""]: int(row["test"]) for row in csv.DictReader(f)}
    if dict(counts) != expected:
        raise SystemExit(f"The labels differ from class_table.csv:\n{dict(counts)}\n{expected}")
    print(f"labels: {len(files)} frames, {sum(counts.values())} signs, same as in class_table.csv", flush=True)

    save_frames(files, images)
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "images/test", "val": "images/test",
                                                   "test": "images/test", "names": names}, sort_keys=False, allow_unicode=True),
                                   encoding="utf-8")
    print(f"done: {len(list(images.glob('*.jpg')))} frames in {images}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--calibration"]:
        calibration()
    else:
        main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/rtsd_test"))
