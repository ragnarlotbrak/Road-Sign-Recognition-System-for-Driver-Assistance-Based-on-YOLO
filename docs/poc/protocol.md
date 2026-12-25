# PoC-1 protocol: CPU inference runtime

Fixed before any measurement. Later changes are listed at the end of this file and never edited in place.

**Linked:** risk R-01, ADR-001, requirements NFR-01 and NFR-02, test AT-11 and AT-12.

## Question
Can the YOLOv8n detector reach at least 30 FPS on the CPU of the target laptop (Intel Core i5-11400H)
by changing only the inference runtime and the input shape, without changing what the model detects?

## Success criteria
1. Speed: mean of preprocess + inference + postprocess is 33.3 ms or less in **each** of three runs, batch 1.
2. Agreement at the same input size: at least 99% of the PyTorch detections (confidence >= 0.25) have an OpenVINO
   detection of the same class with IoU >= 0.90, and at least 99% of the OpenVINO detections have a PyTorch one.

A smaller input (416) is not expected to pass criterion 2. Its agreement is reported for information only,
because its real cost is mAP, which needs the trained weights and the labelled test set.

## Configurations
| Id | Runtime | Input | Frame shape | Purpose |
|---|---|---|---|---|
| A | PyTorch FP32 | 640x640 | square 416x416 | repeats the PA1 baseline |
| B | ONNX Runtime FP32 | 640x640 | square | reserve option |
| C | OpenVINO FP32 | 640x640 | square | main option |
| D | OpenVINO FP32 | 416x416 | square | second step from PA1 |
| E | PyTorch FP32 | 384x640 | 16:9 video frame | baseline on real video shape |
| F | OpenVINO FP32 | 384x640 | 16:9 video frame | main option on real video shape |

## Data
200 frames taken at equal steps from one 1080p dashcam video. For A to D each frame is resized to 416x416, the size
of the dataset images. The video is not ours, so it is not published; its SHA-256 is stored with the results.

## Method
Same as the PA1 speed script: 50 warm-up frames, then all 200 frames, three runs, conf 0.25, NMS IoU 0.7, frames
already decoded in memory. Configurations are interleaved (A..F, A..F, A..F) so that heating of the CPU affects all of
them equally. Nothing else is started during the measurement.

## Known limits, stated in advance
- The trained road sign weights (best.pt) are not in the repository, so the standard COCO weights yolov8n.pt are used.
  The architecture is the same, only the class head differs (80 classes, not 20). Speed is transferable, accuracy is not.
- Therefore this PoC cannot show mAP. The mAP check (NFR-02) stays open until best.pt is available.

## Deviations found in run 1
- 199 frames were read and not 200: one of the last frames of the file cannot be decoded.
- The file is 1280x720 at 25 FPS and not 1080p. The input of the model is the same, 384x640 or 640x640.

## Amendment 1 (after run 1, before run 2)
Run 1 (results_run1.json) showed no gain from OpenVINO at 640x640: 47.5 ms against 46.2 ms for PyTorch. A separate check
of the bare OpenVINO model gave about 23 ms, so the time was lost outside the model. In short diagnostic runs, each in
its own process, the same OpenVINO configuration took 36.8 ms with 6 PyTorch threads and 28.0 ms with 1. Ultralytics uses
PyTorch for pre and post processing, and its thread pool competes with OpenVINO for the same 6 cores.

Changes for run 2 (results.json):
- every configuration runs in its own process, so runtimes do not share thread pools;
- PyTorch gets 1 thread in the ONNX Runtime and OpenVINO configurations; PyTorch configurations keep the Ultralytics default.

Question, criteria, frames, number of runs and all other settings stay the same. Run 1 is kept as evidence. Because the
amendment was made after seeing data, the speed claim is based on run 2 only and must be repeated in week 5 by another member.
