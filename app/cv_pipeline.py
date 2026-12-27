"""Image and video processing: find road signs and return alerts."""
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TRAINED = ROOT / "models" / "best.pt"
# Until the trained model is ready, a stand-in model lets the API run.
# It does not know our road signs.
MODEL_PATH = TRAINED if TRAINED.exists() else ROOT / "yolov8n.pt"
CONFIDENCE = 0.4
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# class name from data.yaml -> alert shown to the driver
ALERTS = {
    "pedestrian_crossing": "Pedestrian crossing",
    "main_road": "You are on the main road",
    "give_way": "Give way",
    "speed_limit": "Speed limit sign ahead",
    "no_stopping": "No stopping",
    "no_overtaking": "No overtaking",
    "no_entry": "No entry",
    "children": "Caution: children",
    "speed_bump_warning": "Speed bump ahead",
    "speed_bump": "Speed bump",
    "pedestrian_warning": "Pedestrian crossing ahead",
    "road_works": "Road works ahead",
    "go_straight": "Go straight only",
    "keep_right": "Keep right",
    "keep_either_side": "Pass on either side",
    "one_way": "One-way road",
    "bus_stop": "Bus stop",
    "parking": "Parking",
    "gas_station": "Gas station",
    "side_road_right": "Side road on the right",
}

model = YOLO(MODEL_PATH)


def detect_frame(frame):
    """One frame in, (frame with boxes, list of signs) out."""
    result = model.predict(source=frame, conf=CONFIDENCE, verbose=False)[0]
    signs = []
    for box in result.boxes:
        name = result.names[int(box.cls)]
        signs.append({
            "sign": name,
            "alert": ALERTS.get(name, name),
            "confidence": round(float(box.conf), 2),
            "box": [round(v) for v in box.xyxy[0].tolist()],  # x1, y1, x2, y2
        })
    return result.plot(), signs


def process_image(input_path: str, output_path: str):
    frame = cv2.imread(input_path)
    if frame is None:
        raise ValueError("Cannot read the image")
    annotated, signs = detect_frame(frame)
    cv2.imwrite(output_path, annotated)
    return {"frames_processed": 1, "model_used": MODEL_PATH.name, "signs": signs}


def process_video(input_path: str, output_path: str):
    cap = cv2.VideoCapture(input_path)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise ValueError("Cannot read the video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (frame.shape[1], frame.shape[0])
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    frames = 0
    found = {}  # one entry per sign type for the whole video
    while ok:
        annotated, signs = detect_frame(frame)
        out.write(annotated)
        for s in signs:
            entry = found.setdefault(s["sign"], {
                "sign": s["sign"],
                "alert": s["alert"],
                "confidence": s["confidence"],
                "first_seen_sec": round(frames / fps, 1),
            })
            entry["confidence"] = max(entry["confidence"], s["confidence"])
        frames += 1
        ok, frame = cap.read()

    cap.release()
    out.release()
    return {"frames_processed": frames, "model_used": MODEL_PATH.name, "signs": list(found.values())}


def process_video_real(input_path: str, output_path: str):
    """Entry point used by main.py. Accepts both images and videos."""
    if Path(input_path).suffix.lower() in IMAGE_TYPES:
        return process_image(input_path, output_path)
    return process_video(input_path, output_path)
