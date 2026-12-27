"""
Road sign recognition on video files and a live camera.

How it works:
  1. A YOLO detector finds the signs in a frame and predicts their type.
  2. The ByteTrack tracker links the same sign across consecutive frames.
  3. The sign type is chosen by voting over all frames of the track, so
     a mistake on a single frame never reaches the screen.
  4. For speed limit signs a second network reads the number.
  5. Boxes, the current speed limit and the latest signs are drawn on the frame.

Run on a laptop:
  python roadsign_pipeline.py --weights best.pt --speed speed_cls.pt --source 0 --show --save trip.mp4
  python roadsign_pipeline.py --weights best.pt --speed speed_cls.pt --source road.mp4 --save out.mp4
"""
import argparse
import csv
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# Class name in the model -> on-screen label
LABELS = {
    "speed_limit": "Speed limit",
    "end_of_limit": "End of limit",
    "stop": "STOP",
    "give_way": "Give way",
    "main_road": "Main road",
    "end_main_road": "End of main road",
    "side_road": "Side road junction",
    "pedestrian_crossing": "Pedestrian crossing",
    "crosswalk_ahead": "Crossing ahead",
    "children": "Children",
    "no_entry": "No entry",
    "no_overtaking": "No overtaking",
    "no_stopping": "No stopping",
    "no_parking": "No parking",
    "no_trucks": "No trucks",
    "roadworks": "Road works",
    "dangerous_curve": "Dangerous curve",
    "road_narrows": "Road narrows",
    "speed_bump_ahead": "Speed bump ahead",
    "speed_bump": "Speed bump",
    "traffic_light_ahead": "Traffic light ahead",
    "go_straight": "Go straight",
    "obstacle_bypass": "Pass obstacle",
    "roundabout": "Roundabout",
    "bus_stop": "Bus stop",
    "parking": "Parking",
    "one_way": "One way",
}
SPEED_CLASS = "speed_limit"
END_CLASS = "end_of_limit"

# Box colour (BGR): red - prohibition, yellow - warning, blue - information
RED, YELLOW, BLUE = (60, 60, 230), (0, 190, 255), (230, 150, 40)
WARNING = {"children", "crosswalk_ahead", "roadworks", "dangerous_curve", "road_narrows",
           "speed_bump_ahead", "traffic_light_ahead", "side_road", "give_way"}
PROHIBIT = {"speed_limit", "stop", "no_entry", "no_overtaking", "no_stopping", "no_parking", "no_trucks"}


def color_of(name):
    return RED if name in PROHIBIT else YELLOW if name in WARNING else BLUE


# ---------------------------------------------------------------- text on the frame
def _font(size):
    """DejaVu ships with matplotlib and is therefore always available."""
    try:
        import matplotlib
        path = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
        return ImageFont.truetype(str(path), size)
    except Exception:
        return ImageFont.load_default()


class TextPainter:
    """Draws text with Pillow (clean anti-aliased font). Rendered labels are cached."""

    def __init__(self):
        self.fonts, self.cache = {}, {}

    def sprite(self, text, size, color, bg):
        key = (text, size, color, bg)
        if key not in self.cache:
            if len(self.cache) > 500:
                self.cache.clear()
            font = self.fonts.setdefault(size, _font(size))
            x0, y0, x1, y1 = font.getbbox(text)
            pad = max(3, size // 4)
            img = Image.new("RGB", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), bg[::-1])
            ImageDraw.Draw(img).text((pad - x0, pad - y0), text, font=font, fill=color[::-1])
            self.cache[key] = np.array(img)[:, :, ::-1]
        return self.cache[key]

    def put(self, frame, text, x, y, size, color=(255, 255, 255), bg=(30, 30, 30)):
        sp = self.sprite(text, size, color, bg)
        H, W = frame.shape[:2]
        x = int(np.clip(x, 0, max(0, W - sp.shape[1])))
        y = int(np.clip(y, 0, max(0, H - sp.shape[0])))
        h, w = min(sp.shape[0], H - y), min(sp.shape[1], W - x)
        frame[y:y + h, x:x + w] = sp[:h, :w]


# ---------------------------------------------------------------- track of a single sign
class SignTrack:
    def __init__(self, tid):
        self.id = tid
        self.votes = defaultdict(float)   # sign type -> sum of confidences
        self.hits = 0
        self.best_conf = 0.0
        self.speed_sum = None             # summed probabilities over the speed values
        self.speed_weight = 0.0
        self.last_seen = 0
        self.confirmed = False
        self.crop, self.crop_area = None, 0

    @property
    def name(self):
        return max(self.votes, key=self.votes.get)

    @property
    def share(self):
        """Share of votes for the winning type: 1.0 means that all frames agree."""
        return self.votes[self.name] / max(sum(self.votes.values()), 1e-9)


class RoadSignPipeline:
    def __init__(self, weights, speed_weights=None, conf=0.35, imgsz=960, min_hits=3,
                 speed_conf=0.6, device=None):
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.det = YOLO(str(weights))
        self.names = self.det.names
        self.speed = YOLO(str(speed_weights)) if speed_weights else None
        self.conf, self.imgsz = conf, imgsz
        self.min_hits, self.speed_conf = min_hits, speed_conf
        self.text = TextPainter()
        self.reset()

    def reset(self):
        """Call before every new video."""
        self.tracks = {}
        self.frame_no = 0
        self.limit, self.limit_track = None, None
        self.recent = deque(maxlen=4)
        self.events = []
        self.ms = deque(maxlen=60)
        self.all_ms = []
        if getattr(self.det, "predictor", None) is not None:
            self.det.predictor = None     # resets the tracker state

    # ------------------------------------------------------------ reading the number
    def _read_speed(self, crops):
        res = self.speed.predict(crops, verbose=False, device=self.device)
        return [r.probs.data.cpu().numpy() for r in res]

    def _speed_value(self, tr):
        """Number on the sign, or None if the model is not confident."""
        if tr.speed_sum is None or tr.speed_weight == 0:
            return None
        p = tr.speed_sum / tr.speed_weight
        i = int(p.argmax())
        return int(self.speed.names[i]) if p[i] >= self.speed_conf else None

    @staticmethod
    def square_crop(frame, box, margin=0.1):
        x1, y1, x2, y2 = box
        side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
        cx, cy, H, W = (x1 + x2) / 2, (y1 + y2) / 2, *frame.shape[:2]
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        return frame[b:d, a:c]

    # ------------------------------------------------------------ one frame
    def step(self, frame, t):
        """Processes one frame. t is the time in seconds. Returns the confirmed signs in the frame."""
        t0 = time.perf_counter()
        self.frame_no += 1
        # The threshold is low on purpose: ByteTrack uses weak boxes to avoid losing a sign.
        r = self.det.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.1, iou=0.6,
                           agnostic_nms=True, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        visible = []
        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            rows = zip(boxes, r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())
            for box, tid, cls, conf in rows:
                tr = self.tracks.setdefault(tid, SignTrack(tid))
                tr.votes[self.names[cls]] += conf
                tr.hits += 1
                tr.best_conf = max(tr.best_conf, conf)
                tr.last_seen = self.frame_no
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > tr.crop_area:
                    crop = self.square_crop(frame, box)
                    if crop.size:
                        tr.crop, tr.crop_area = crop.copy(), area
                visible.append((tr, box))

        # Only speed limit signs are read. Larger crops weigh more because their digits are clearer.
        if self.speed:
            todo = []
            for tr, box in visible:
                if tr.name == SPEED_CLASS and min(box[2] - box[0], box[3] - box[1]) >= 14:
                    crop = self.square_crop(frame, box)
                    if crop.size:
                        todo.append((tr, crop, float(box[2] - box[0])))
            if todo:
                for (tr, _, w), p in zip(todo, self._read_speed([c for _, c, _ in todo])):
                    tr.speed_sum = p * w if tr.speed_sum is None else tr.speed_sum + p * w
                    tr.speed_weight += w

        for tr, _ in visible:
            if not tr.confirmed and tr.hits >= self.min_hits and tr.best_conf >= self.conf and tr.share >= 0.6:
                tr.confirmed = True
                tr.first_time = t
                self.recent.appendleft(tr)
                self.events.append(tr)
            if tr.confirmed:
                self._update_limit(tr)

        # Drop tracks that have not been seen for a long time
        for tid in [i for i, tr in self.tracks.items() if self.frame_no - tr.last_seen > 90]:
            del self.tracks[tid]

        dt = (time.perf_counter() - t0) * 1000
        self.ms.append(dt)
        self.all_ms.append(dt)
        return [(tr, box) for tr, box in visible if tr.confirmed]

    def _update_limit(self, tr):
        if tr.name == SPEED_CLASS:
            value = self._speed_value(tr)
            if value is not None and (self.limit_track is None or tr.id >= self.limit_track):
                self.limit, self.limit_track = value, tr.id
        elif tr.name == END_CLASS and (self.limit_track is None or tr.id > self.limit_track):
            self.limit, self.limit_track = None, tr.id

    def label(self, tr):
        text = LABELS.get(tr.name, tr.name)
        if tr.name == SPEED_CLASS:
            v = self._speed_value(tr) if self.speed else None
            text += f" {v}" if v is not None else " ?"
        return text

    # ------------------------------------------------------------ drawing
    def draw(self, frame, shown):
        H, W = frame.shape[:2]
        s = H / 720
        fs = max(11, int(16 * s))
        for tr, box in shown:
            x1, y1, x2, y2 = map(int, box)
            col = color_of(tr.name)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, max(2, int(2 * s)))
            self.text.put(frame, f"{self.label(tr)}  {tr.share * 100:.0f}%", x1, y1 - int(fs * 1.7), fs, bg=col)

        # Current speed limit, top left
        if self.limit is not None:
            c, rad = (int(75 * s), int(75 * s)), int(56 * s)
            cv2.circle(frame, c, rad, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, c, rad, (40, 40, 220), max(3, int(11 * s)), cv2.LINE_AA)
            size = int((44 if self.limit < 100 else 34) * s)
            sp = self.text.sprite(str(self.limit), size, (20, 20, 20), (255, 255, 255))
            y, x = c[1] - sp.shape[0] // 2, c[0] - sp.shape[1] // 2
            frame[y:y + sp.shape[0], x:x + sp.shape[1]] = np.minimum(
                frame[y:y + sp.shape[0], x:x + sp.shape[1]], sp)

        # Latest recognised signs in a strip at the bottom: at the top or right they would hide the roadside
        x, y, th = int(12 * s), H - int(100 * s), int(54 * s)
        for tr in self.recent:
            if tr.crop is None:
                continue
            text = self.text.sprite(self.label(tr), max(10, int(14 * s)), (255, 255, 255), (30, 30, 30))
            if x + th + text.shape[1] > W - 10:
                break
            frame[y:y + th, x:x + th] = cv2.resize(tr.crop, (th, th), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(frame, (x, y), (x + th, y + th), color_of(tr.name), max(1, int(2 * s)))
            x += th + int(6 * s)
            self.text.put(frame, self.label(tr), x, y + int(14 * s), max(10, int(14 * s)))
            x += text.shape[1] + int(20 * s)

        ms = float(np.mean(self.ms)) if self.ms else 0
        self.text.put(frame, f"{1000 / max(ms, 1e-6):.0f} FPS   {ms:.0f} ms   signs: {len(self.events)}",
                      int(12 * s), H - int(38 * s), fs)
        return frame

    def event_rows(self):
        """Log: which signs were recognised and when."""
        rows = []
        for tr in self.events:
            speed = self._speed_value(tr) if self.speed and tr.name == SPEED_CLASS else None
            rows.append({"time_s": round(tr.first_time, 2), "track": tr.id, "sign": tr.name,
                         "label": LABELS.get(tr.name, tr.name), "speed": speed if speed is not None else "",
                         "agreement": round(tr.share, 3), "best_conf": round(tr.best_conf, 3),
                         "frames": tr.hits})
        return rows


# ---------------------------------------------------------------- video sources
class LiveCamera:
    """Camera in a separate thread: always processes the newest frame, so no lag builds up."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera: {source}")
        self.frame, self.new, self.alive = None, threading.Event(), True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
            else:
                self.frame = f
            self.new.set()

    def read(self):
        self.new.wait(timeout=10)
        self.new.clear()
        return (self.alive and self.frame is not None), self.frame

    def release(self):
        self.alive = False
        time.sleep(0.1)
        self.cap.release()


def to_h264(src, dst, audio_from=None):
    """Re-encodes to H.264 so the video plays in browsers and PowerPoint. Audio comes from the source."""
    if not shutil.which("ffmpeg"):
        shutil.move(src, dst)
        return
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if audio_from:
        cmd += ["-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(dst)]
    subprocess.run(cmd, check=True)
    Path(src).unlink(missing_ok=True)


def run(pipe, source, save=None, show=False, max_seconds=None):
    """Processes a video or a camera. Returns statistics and writes a .csv log next to the video."""
    live = isinstance(source, int) or str(source).isdigit() or str(source).startswith(("rtsp", "http"))
    if live:
        cap = LiveCamera(int(source) if str(source).isdigit() else source)
        fps = 20.0
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pipe.reset()
    writer, tmp, n, written, t_start = None, None, 0, 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time() - t_start if live else n / fps
            if max_seconds and t > max_seconds:
                break
            frame = frame.copy()
            frame = pipe.draw(frame, pipe.step(frame, t))
            n += 1
            if save:
                if writer is None:
                    Path(save).parent.mkdir(parents=True, exist_ok=True)
                    tmp = str(Path(save).with_suffix(".tmp.mp4"))
                    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
                # Camera frames arrive unevenly: repeat the frame so the recording runs in real time
                target = int(t * fps) + 1 if live else written + 1
                while written < target:
                    writer.write(frame)
                    written += 1
            if show:
                cv2.imshow("Road Sign Recognition (q - quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    rows = pipe.event_rows()
    if save and writer is not None:
        to_h264(tmp, save, None if live else source)
        with open(Path(save).with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, ["time_s", "track", "sign", "label", "speed", "agreement", "best_conf", "frames"])
            w.writeheader()
            w.writerows(rows)
    ms = np.array(pipe.all_ms[5:] or pipe.all_ms or [0.0])   # the first frames are warm-up
    return {"frames_processed": n, "signs": len(rows), "mean_ms": round(float(ms.mean()), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "fps": round(1000 / max(float(ms.mean()), 1e-6), 1), "events": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Road sign recognition")
    ap.add_argument("--weights", required=True, help="detector weights, best.pt")
    ap.add_argument("--speed", default=None, help="speed reader weights, speed_cls.pt")
    ap.add_argument("--source", default="0", help="camera index, video file or rtsp://")
    ap.add_argument("--save", default=None, help="where to save the annotated video")
    ap.add_argument("--show", action="store_true", help="show a window")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    a = ap.parse_args()
    stats = run(RoadSignPipeline(a.weights, a.speed, conf=a.conf, imgsz=a.imgsz), a.source, a.save, a.show)
    print({k: v for k, v in stats.items() if k != "events"})
    for e in stats["events"]:
        print(f"{e['time_s']:8.1f} s  {e['label']} {e['speed']}")
