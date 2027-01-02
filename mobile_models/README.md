# RSR-36: models for the phone

Use **`yolo11n_960_544x960.tflite`** first. If the phone is too slow or gets hot, try `yolo11n_640_384x640.tflite`.

| File | Purpose | Input | Threshold | Recognised on RTSD test |
|---|---|---|---|---|
| `yolo11n_960_544x960.tflite` | detector, recommended | 1×3×544×960 | 0.30 | 88.1% |
| `yolo11n_640_384x640.tflite` | detector, lighter | 1×3×384×640 | 0.35 | 80.9% |
| `speed_cls_96x96.tflite` | reads the number on a `speed_limit` sign | 1×3×96×96 | 0.60 | not measured on RTSD |
| `labels.txt`, `speed_labels.txt` | class names, one per line, in the order of the model output | | | |

On all 1,799 test frames the two TFLite detectors gave the same accuracy as the PyTorch models. YOLO11s (38 MB) is not stored here; `export_models.py` creates it.

## Detector

1. Resize the frame with its proportions kept and fill the rest with grey (114). Use RGB, divide by 255, type float32, order **channels, height, width** (not height, width, channels).
2. Output: 1×24×N. Rows 0-3 are centre x, centre y, width and height **as a share of the model input, from 0 to 1**: multiply x and width by 960 (or 640), y and height by 544 (or 384). Rows 4-23 are the probabilities of the 20 classes. N is 10,710 or 5,040.
3. Keep boxes above the threshold from the table and run NMS (IoU 0.6). NMS is not inside the model.
4. Subtract the grey border and divide by the resize factor to get the position in the original frame.

## Speed limit

1. Cut out the sign as a square with a 10% margin, resize it to 96x96, RGB, divide by 255, same channel order.
2. Output: 11 probabilities. **The order is alphabetical: 100, 110, 120, 20, 30 ... 90.** Always use `speed_labels.txt`.
3. Use the rule of `app/speed_reader.py`: at least 3 frames, sign 20 px or wider, mean probability 0.6 or more. Otherwise show the sign without a number.

Not measured yet: speed and heating on a real phone.
