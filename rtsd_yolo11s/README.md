# Development of a YOLO-Based Road Sign Recognition System for Driver Assistance

The system finds road signs in dashcam video, names 20 sign types and reads the number on speed limit signs.

1. YOLO11s detects the signs.
2. ByteTrack links the same sign across frames, and the type is chosen by voting.
3. A YOLO11n classifier reads the speed value (20-120 km/h).
4. Boxes, the current limit and the latest signs are drawn on the video. A `.csv` log is saved next to it.

## Run

Python 3.10 or newer is required. For real-time speed, first install PyTorch with CUDA (command on pytorch.org).

```
pip install -r requirements.txt
python roadsign_pipeline.py --weights models/best.pt --speed models/speed_cls.pt --source road.mp4 --save output/road.mp4
python roadsign_pipeline.py --weights models/best.pt --speed models/speed_cls.pt --source 0 --show --save output/trip.mp4
```

`--source 0` is the camera; `q` closes the window. On Windows, drag a video onto `run_video.bat` or start `run_camera.bat`.

## Results on the RTSD test set (1,799 frames, 2,569 signs)

| Model | mAP@0.5 | mAP@0.5:0.95 | Recognition accuracy | Precision | FPS (Tesla T4) |
|---|---|---|---|---|---|
| **YOLO11s** | 0.949 | 0.697 | 91.2% | 89.8% | 49.6 |
| YOLOv8s | 0.937 | 0.686 | 88.6% | 91.1% | 43.7 |
| YOLOv10s | 0.942 | 0.694 | 87.7% | 90.4% | 49.6 |

The figures describe Russian roads. Roads of Kazakhstan have not been tested yet.

## Contents

- `roadsign_pipeline.py` - the program
- `models/` - trained weights
- `notebooks/` - data preparation, training and testing (Colab and Kaggle)
- `results/` - tables, list of dataset frames, training logs
- `report/` - results chapter in LaTeX with figures
