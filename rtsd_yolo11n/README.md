# RSR-33: YOLO11n for the phone, compared with YOLO11s

YOLO11n at 960 px is 2.3 times faster than YOLO11s on a CPU and recognises 3.1 percentage points fewer signs. It is the recommended model for the phone.

Both models use the same RTSD frames, settings and seed (dataset fingerprint `39b34d`). Test set: 1,799 frames, 2,569 signs.

| Model and frame size | mAP@0.5 | mAP@0.5:0.95 | Recognition accuracy | Precision | CPU, ms | Parameters |
|---|---|---|---|---|---|---|
| YOLO11s, 960 px | 0.949 | 0.697 | 91.2% | 89.8% | 224 | 9.4 M |
| **YOLO11n, 960 px** | 0.935 | 0.672 | 88.1% | 88.7% | 97 | 2.6 M |
| YOLO11s, 640 px (trained at 960) | 0.909 | 0.646 | 83.5% | 90.2% | 123 | 9.4 M |
| YOLO11n, 640 px | 0.869 | 0.612 | 80.9% | 85.4% | 58 | 2.6 M |

CPU time: PyTorch, one frame, Kaggle machine with 4 cores. It shows the ratio between the models, not the speed on a phone.

- **The loss is statistically reliable:** 3.1 points, 95% interval 1.6 to 4.6.
- **Small signs suffer most:** under 20 px, 60.5% of signs are recognised instead of 73.7%. From 32 px the two models are almost equal.
- **Weakest class:** pedestrian crossing, 71.2% instead of 83.2%.
- **A smaller frame is worse than a smaller model:** YOLO11n at 960 px is both faster and more accurate than YOLO11s at 640 px.

YOLO11n at 960 px stopped after 48 epochs by early stopping, the best epoch was 33. At 640 px all 50 epochs were used, the best was 44.

Not measured yet: speed and heating on a real phone, roads of Kazakhstan.

- `models/` - trained weights; `notebooks/` - training and comparison; `results/` - tables and training logs; `report/` - thesis section in LaTeX
- Files for the phone are in `mobile_models/` (RSR-36)
