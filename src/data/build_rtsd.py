"""Build a balanced 640x640 YOLO dataset from RTSD.

Kaggle notebook (dataset "watchman/rtsd-dataset" attached):
    !python build_rtsd.py
Check the selection only (no images needed):
    python build_rtsd.py --src FOLDER_WITH_JSON --dry-run
"""
import argparse, collections, csv, datetime as dt, json, random, re, shutil
from pathlib import Path

CLASSES = {  # RTSD code -> name
    "5_19_1": "pedestrian_crossing", "2_1": "main_road", "2_4": "give_way",
    "3_24": "speed_limit", "3_27": "no_stopping", "3_20": "no_overtaking",
    "3_1": "no_entry", "1_23": "children", "1_17": "speed_bump_warning",
    "5_20": "speed_bump", "1_22": "pedestrian_warning", "1_25": "road_works",
    "4_1_1": "go_straight", "4_2_1": "keep_right", "4_2_3": "keep_either_side",
    "5_5": "one_way", "5_16": "bus_stop", "6_4": "parking",
    "7_3": "gas_station", "2_3_2": "side_road_right",
}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SIZE, CAP, PER_SERIES, GAP, SEED = 640, 600, 8, 30, 42


def when(name):
    d, m, y, H, M, S = map(int, re.search(r"autosave(\d\d)_(\d\d)_(\d{4})_(\d\d)_(\d\d)_(\d\d)", name).groups())
    return dt.datetime(y, m, d, H, M, S)


def load(src):
    """file name -> (width, height, [(class_id, x, y, w, h)])"""
    ids = {code: i for i, code in enumerate(CLASSES)}
    frames = {}
    for js in ("train_anno.json", "val_anno.json"):
        data = json.load(open(next(src.rglob(js))))
        code = {c["id"]: c["name"] for c in data["categories"]}
        boxes = collections.defaultdict(list)
        for a in data["annotations"]:
            if code[a["category_id"]] in ids:
                boxes[a["image_id"]].append((ids[code[a["category_id"]]], *a["bbox"]))
        for im in data["images"]:
            frames[Path(im["file_name"]).name] = (im["width"], im["height"], boxes[im["id"]])
    return frames


def square_crop(W, H, boxes, rarity, rng):
    """Square of side H around the rarest sign. Returns x0, labels, areas to grey out."""
    main = min(boxes, key=lambda b: rarity[b[0]])
    cx = main[1] + main[3] / 2
    lo, hi = max(0, cx - H + main[3]), min(W - H, cx - main[3])
    x0 = int(rng.uniform(lo, hi)) if hi > lo else int(min(max(cx - H / 2, 0), W - H))
    labels, hide = [], []
    for c, x, y, w, h in boxes:
        left, right = max(x - x0, 0), min(x + w - x0, H)
        if right <= left:
            continue
        if (right - left) / w >= 0.6:
            labels.append((c, (left + right) / 2 / H, (y + h / 2) / H, (right - left) / H, h / H))
        else:  # mostly cut off: hide it instead of leaving it unlabelled
            hide.append((int(left), y, int(right), y + h))
    return x0, labels, hide


def select(frames):
    rng = random.Random(SEED)
    # series = frames recorded less than GAP seconds apart; a series never spans two splits
    series, last, items = 0, None, []
    rarity = collections.Counter(b[0] for f in frames.values() for b in f[2])
    for name in sorted(frames, key=lambda n: (when(n), n)):
        if last is None or (when(name) - last).total_seconds() > GAP:
            series += 1
        last = when(name)
        W, H, boxes = frames[name]
        if boxes:
            x0, labels, hide = square_crop(W, H, boxes, rarity, rng)
            if labels:
                items.append(dict(name=name, series=series, x0=x0, side=H, labels=labels, hide=hide))

    # split whole series, stratified by class
    per_series = collections.defaultdict(collections.Counter)
    for it in items:
        per_series[it["series"]].update(l[0] for l in it["labels"])
    total = sum(per_series.values(), collections.Counter())
    have = {s: collections.Counter() for s in SPLITS}
    where = {}
    order = sorted(per_series, key=lambda g: (min(total[c] for c in per_series[g]), rng.random()))
    for g in order:
        useful = {c: min(n, CAP // 4) for c, n in per_series[g].items()}
        best = max(SPLITS, key=lambda s: sum(
            n * (SPLITS[s] - have[s][c] / total[c]) / SPLITS[s] / total[c] for c, n in useful.items()))
        where[g] = best
        have[best].update(per_series[g])

    # take images until each class reaches its cap, rarest classes first
    chosen, got, used = [], {s: collections.Counter() for s in SPLITS}, collections.Counter()
    rng.shuffle(items)
    taken = set()
    for c in sorted(total, key=total.get):
        # round robin over series so one long drive does not dominate
        pool = collections.defaultdict(list)
        for it in items:
            if any(l[0] == c for l in it["labels"]):
                pool[it["series"]].append(it)
        queue = [group[i] for i in range(PER_SERIES) for group in pool.values() if i < len(group)]
        for it in queue:
            s = where[it["series"]]
            limit = CAP * SPLITS[s]
            if it["name"] in taken or got[s][c] >= limit:
                continue
            add = collections.Counter(l[0] for l in it["labels"])
            if any(got[s][k] + n > limit * 1.25 for k, n in add.items()):
                continue
            if any(used[it["series"], k] >= PER_SERIES for k in add):
                continue
            taken.add(it["name"])
            got[s].update(add)
            used.update((it["series"], k) for k in add)
            chosen.append(dict(it, split=s))
    return chosen, got


def report(chosen, got):
    lines = ["| class | train | val | test | total |", "|---|---|---|---|---|"]
    totals = []
    for i, name in enumerate(CLASSES.values()):
        n = [got[s][i] for s in SPLITS]
        totals.append(sum(n))
        lines.append(f"| {name} | {n[0]} | {n[1]} | {n[2]} | {sum(n)} |")
    sizes = collections.Counter(c["split"] for c in chosen)
    lines.append(f"\nImages: {len(chosen)} {dict(sizes)}. Boxes: {sum(totals)}. "
                 f"Imbalance (max/min): {max(totals) / max(1, min(totals)):.1f}")
    return "\n".join(lines)


def write(chosen, src, out):
    import cv2
    paths = {p.name: p for p in src.rglob("*.jpg")}
    missing = [c["name"] for c in chosen if c["name"] not in paths]
    if missing:
        raise SystemExit(f"{len(missing)} frames not found under {src}, e.g. {missing[:3]}")
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    for c in chosen:
        img = cv2.imread(str(paths[c["name"]]))
        img = img[:, c["x0"]:c["x0"] + c["side"]].copy()
        for x1, y1, x2, y2 in c["hide"]:
            img[y1:y2, x1:x2] = 114
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "images" / c["split"] / c["name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / c["split"] / (Path(c["name"]).stem + ".txt")).write_text(
            "".join("%d %.6f %.6f %.6f %.6f\n" % l for l in c["labels"]))
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES.values()))
    (out / "data.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "series", "crop_x", "crop_side"])
        w.writerows([c["name"], c["split"], c["series"], c["x0"], c["side"]] for c in chosen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, default=Path("rtsd_yolo"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    chosen, got = select(load(a.src))
    text = report(chosen, got)
    print(text)
    if not a.dry_run:
        write(chosen, a.src, a.out)
        (a.out / "REPORT.md").write_text(text + "\n")
        shutil.make_archive(str(a.out), "zip", a.out)
        print("Done:", f"{a.out}.zip")
