# Road Sign Recognition System for Driver Assistance Based on YOLO

A system that detects and classifies road signs in images and video from a windshield camera and alerts the driver to relevant signs. The project compares YOLO11s, YOLOv8s and YOLOv10s under identical settings. The application uses YOLO11s and a second small network that reads the number on speed limit signs, so a warning looks like `Speed Limit 60`.

Bachelor's thesis, Astana IT University, 2027. Group SE-2423.

## Problem Statement

Drivers can miss or misread road signs because of fatigue, distraction, unfamiliar roads, poor weather or low light. A missed sign, such as a speed limit, can lead to a traffic violation or an accident. Many vehicles have no built-in sign recognition. Existing solutions are either tied to proprietary hardware or rely on map data, which can be outdated and does not include temporary signs.

Camera-based detection is also difficult. Signs are often small and far away, detection accuracy drops at night, in rain and in fog, and the model must still run in real time on limited hardware. Published studies mostly propose modified versions of a single baseline model, so it remains unclear which standard lightweight YOLO version a developer should start from. This project builds an open and reproducible recognition module and selects its base model through a controlled comparison.

## Target Users and Expected Outcomes

The target users are drivers of vehicles without factory sign recognition who use a smartphone or a dashcam, and developers who need an open sign recognition module for their own driver assistance applications. Evidence from the target users is being collected through a survey and interviews (see Documentation).

The expected outcomes are:

1. A trained road sign detection model, selected after comparing YOLO11s, YOLOv8s and YOLOv10s under identical training settings.
2. An evaluation report with precision, recall and mAP@0.5 for clear, night, rain and fog conditions, together with inference speed (FPS and latency) measured against a real-time threshold of 30 FPS.
3. A prototype API that processes images and video and returns detected signs and alerts.
4. A documented repository with tests and run instructions.

## Team and Supervisor

| Name | Role | Responsibilities |
|---|---|---|
| Kassenov Abdulkarim | Software Engineer | Video pipeline, API and application |
| Ryskali Mansur | Data Engineer | Dataset collection, cleaning and validation |
| Atalykov Sultan | ML Engineer | Model training, comparison and evaluation |

Supervisor: Kamila Tanyrbergenova

## Scope

In scope: detection and classification of 20 road sign classes, including speed limits, stop, give way, main road, pedestrian crossing, no entry and no overtaking (the full list is in [app/signs.py](app/signs.py)). The number is read on speed limit signs from 20 to 120 km/h. The system accepts an image, a video file or a camera stream as input, produces visual alerts, and is evaluated separately under clear, night, rain and fog conditions.

Out of scope: vehicle control, lane detection, other driver assistance functions, and optimisation for embedded in-vehicle boards. Speed is measured on the prototype hardware.

## Current Status

The trained YOLO11s detector and the speed reader work in the application: a video is sent to the API, the signs are tracked and every sign gives one warning.

Results of the detectors on the RTSD test set (1,799 frames, 2,569 signs, 960 px, Tesla T4):

| Model | mAP@0.5 | Found and named correctly | Precision | FPS |
|---|---|---|---|---|
| YOLO11s | 0.949 | 91.2% | 89.8% | 49.6 |
| YOLOv8s | 0.937 | 88.6% | 91.1% | 43.7 |
| YOLOv10s | 0.942 | 87.7% | 90.4% | 49.6 |

The 95% intervals of the models overlap, so the table does not prove that YOLO11s is better. The speed reader is correct on 96.6% of 618 test photos and on 71.2% of the signs up to 40 px. Details are in [rtsd_yolo11s/](rtsd_yolo11s/README.md).

Measured in the application on a laptop with an i5-11400H, same test frames:

| Option | FPS of the detector | FPS of the whole chain | mAP@0.5 | Found and named correctly |
|---|---|---|---|---|
| INT8 model on the CPU, default | 34.7 | 33.8 | 0.941 | 91.6% |
| NVIDIA RTX 3050 with CUDA, optional | 67.3 | 59.3 | 0.943 | 91.2% |
| The same model without INT8 on the CPU | 14.1 | 13.8 | 0.943 | 91.2% |

The target of 30 FPS (NFR-01, NFR-03) is reached on the CPU. With the video with drawn signs saved, as on the web page, it was 32.0 FPS in one run. Details are in [ADR-005](docs/adr/ADR-005.md).

Known limits:

- The frames of the dataset were filmed in Russia. The system has not been tested on roads of Kazakhstan.
- Training and test frames come from different recordings, but from the same 12 days, so other roads and weather can give lower results.
- Night, rain and fog have not been tested separately.

Next steps: set an accuracy limit for RTSD (NFR-02), label our own test videos (AT-14, AT-15), test the installation on a clean computer (AT-16).

## Dataset

**The application does not need the dataset.** It is only needed to train a model or to measure its accuracy again.

The detector was trained on frames of RTSD, the Russian Traffic Sign Dataset (Kaggle, `watchman/rtsd-dataset`): 8,173 training, 1,782 validation and 1,799 test frames with 20 classes. The list of frames is in [dataset_manifest.csv](rtsd_yolo11s/results/dataset_manifest.csv), the preparation is in the [notebooks](rtsd_yolo11s/notebooks/). The full dataset is 18.7 GB. The test frames alone (about 200 MB) can be downloaded without an account:

```bash
   python src/data/download_rtsd_test.py
```

Kaggle gives no licence for RTSD, so its images are not stored in Git and must not be published.

Two other datasets are described in this repository. Do not measure the current model on them:

| Files | What it is | Why it does not fit the current model |
|---|---|---|
| `data/manifest.csv`, `src/data/build_rtsd.py` | Another selection of RTSD, 8,560 frames | Only 11 of its 20 class names are the same and the numbers of the classes differ. 460 of its 1,296 test frames were training frames of the model |
| [dataset-plan.md](docs/data/dataset-plan.md), `src/data/build_dataset.py` | The first dataset, 4,770 images | Other classes, for example a separate class for each speed limit |

## Selected Technologies

Training and evaluation use Python 3, Ultralytics (YOLO11s, YOLOv8s, YOLOv10s, YOLO11n-cls for the numbers) and PyTorch on a T4 GPU. The application uses ByteTrack to follow signs, OpenVINO to run the detector on the CPU, OpenCV for reading and writing video, and FastAPI with Uvicorn for the API. The web page is one HTML file without libraries. Tests are written with pytest. Version control is Git and GitHub, and tasks are tracked in YouTrack. The main choices are explained in [docs/adr/](docs/adr/).

`requirements.txt` lists the dependencies of the API. The notebook installs the training dependencies itself.

## Documentation

| Document | Location |
|---|---|
| Requirements, acceptance tests, backlog and risks | [docs/pa2/](docs/pa2/) |
| Decisions | [docs/adr/](docs/adr/) |
| Speed and accuracy measurements | [docs/poc/](docs/poc/) |
| Training, results and figures of the current model | [rtsd_yolo11s/](rtsd_yolo11s/README.md) |
| Plan and report of the first dataset | [docs/data/](docs/data/) |
| Use of AI tools | [docs/ai-log.md](docs/ai-log.md) |

The documents of PA1 (proposal, literature review, survey, comparisons) are not in the repository yet.

## Repository Structure

```text
app/                                    API, detector, speed reader, warning rules
app/static/index.html                   Web page
rtsd_yolo11s/                           Trained weights, training notebooks, results
poc/                                    Measurements and the demo video
src/data/                               Dataset scripts
tests/                                  Automated tests
docs/                                   Requirements, decisions, measurements
models/                                 Other exports for comparisons, created locally, not in Git
dataset_check_and_baseline_test.ipynb   First YOLOv8n baseline on the first dataset
requirements.txt                        Dependencies of the API
requirements-dev.txt                    Also the packages for tests and export
```

The `uploads` and `results` folders are created by the API at runtime and are not tracked by Git.

## How to Run

### Web page and API on a local machine

1. Clone the repository and open its folder:

```bash
   git clone https://github.com/ragnarlotbrak/Road-Sign-Recognition-System-for-Driver-Assistance-Based-on-YOLO.git
   cd Road-Sign-Recognition-System-for-Driver-Assistance-Based-on-YOLO
```

2. Create and activate a virtual environment (Python 3.13):

```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
```

3. Install the dependencies and start the server. The trained models are in the repository:

```bash
   pip install -r requirements-dev.txt
   uvicorn app.main:app
```

The API uses the INT8 model on the CPU. With an NVIDIA card it can be about 1.8 times faster. For this, install PyTorch with CUDA (about 2 GB), then the API uses the card by itself:

```bash
   pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Another model can be set with the variable `RSR_MODEL`. If that model does not have the 20 project classes, the API reports `"placeholder_model": true`.

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and choose a video. A video with one drawn sign can be made with this command:

```bash
   python poc/make_demo_video.py demo.mp4 40
```

The page shows one warning, `Speed Limit 40`. If the number cannot be read, the warning is `Speed Limit` without a number. The uploaded video is deleted after processing, the result within 24 hours while the server runs. The result can be played on the page if the server runs on Windows. On other systems it can only be downloaded.

The same without the page:

```bash
   curl -F "file=@demo.mp4" http://127.0.0.1:8000/api/v1/videos
   curl http://127.0.0.1:8000/api/v1/videos/<id>
   curl http://127.0.0.1:8000/api/v1/videos/<id>/warnings.csv
```

All endpoints are described at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Testing

Automated tests of the application: `python -m pytest`. The tests with the real models take about a minute.

The proof of concept is in [poc/](poc/), its protocol and results are in [docs/poc/](docs/poc/). Decisions are in [docs/adr/](docs/adr/), requirements, backlog and risks in [docs/pa2/](docs/pa2/).

## Workflow

Each task has a YouTrack ID, for example `RSR-43`. Work is done in a branch named after this ID, for example `RSR-43-faster-resize`, and commit messages start with the ID, for example `RSR-43 Resize full HD frames with INTER_LINEAR before saving`. YouTrack is connected to this repository, so such commits appear in the task. Changes are merged into `main` through a pull request reviewed by another team member, and the branch is deleted after the merge. Secrets such as Kaggle keys are never committed.

This rule is followed from task RSR-43 (30 December 2026). Most earlier branches and commits have no task ID. The backlog of [docs/pa2/backlog.csv](docs/pa2/backlog.csv) was moved to YouTrack on the same day.

Submissions are marked with Git tags. The first one is `Prob_period1`. The pre-defense submissions will get the tags `pre-defense-1`, `pre-defense-2` and `final-pre-defense`.

## Links

YouTrack project (RSR): [rsr-diploma.youtrack.cloud](https://rsr-diploma.youtrack.cloud)

Dataset: [RTSD on Kaggle](https://www.kaggle.com/datasets/watchman/rtsd-dataset)
