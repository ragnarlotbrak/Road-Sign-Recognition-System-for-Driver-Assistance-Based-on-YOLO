# AI use log

## 25 December 2026, PA2
**Tool:** Claude Code, model Claude Opus 5.6.

**Prompt (original, Russian):** the file "Assignment 2 (1).docx" and the text "надо сделать ассаймент" (the assignment has to be done).

**What the tool did on its own from this prompt**
- read the assignment, the PA1 report and the repository;
- wrote and committed the PoC protocol, the benchmark and its two runs;
- wrote app/, tests/, poc/, docs/adr/, docs/pa2/ and the first draft of the PA2 report;
- proposed requirements, estimates, risks, probabilities, prices and owners.

**What the team has to check:** see section 9 of the PA2 report.

## 28 December 2026, integration of the trained model
**Tool:** Claude Code, model Claude Opus 5.6.

**Prompts (original, Russian):** "нам надо доделать проект сперва уточни что мы можем сделать что бы он был полнее", the file HANDOFF.md with the text "новую модель возьми и так же должен быть новый датасет если оно вообще нужно", "проверь снова гитхаб если нужен датасет".

**What the tool did**
- merged feature/rtsd-yolo11s into the branch feature/integrate-yolo11s;
- wrote app/speed_reader.py and app/export_model.py, changed app/signs.py, app/domain.py, app/detector.py, app/warning_rules.py and app/cv_pipeline.py;
- wrote and changed tests;
- wrote src/data/download_rtsd_test.py and poc/check_yolo11s.py and measured speed and accuracy (docs/poc/yolo11s_*.json);
- found that clear signs on a real video gave no warning, because the tracker lost small fast signs, and changed the matching (ADR-004). It also changed the warning rules BR-01 and added BR-07;
- changed README.md, docs/pa2/requirements.md, docs/adr/ADR-001.md, wrote ADR-004.

**Choices of the tool that the team has to confirm**
- signs smaller than 20 px are not read (HANDOFF.md says 14 px), because the reader was wrong in 4 of 7 answers between 14 and 20 px;
- a speed limit without a number is reported only when the sign is out of sight for 1.0 s;
- boxes are made two times larger for matching in the tracker. This and the new rules were chosen on one dashcam video, so the video cannot be used as test data any more;
- the default frame size is 544x960, although it does not reach NFR-01.

**What the team has to check:** the author must be able to explain the added code. NFR-01 and NFR-02 are decisions of the team.

## 28 December 2026, speed
**Tool:** Claude Code, model Claude Opus 5.6.

**Prompt (original, Russian):** "Займись скоростью".

**What the tool did**
- measured where the time goes and compared the CPU, the integrated graphics and the RTX 3050;
- wrote poc/quantize_model.py and made the INT8 model in rtsd_yolo11s/models/. The first attempt lost accuracy (precision 64%), this was found by the test on 1,799 frames and corrected;
- changed app/detector.py so that the model and the device are chosen automatically;
- changed poc/check_yolo11s.py, src/data/download_rtsd_test.py, app/export_model.py, the tests and the documents, wrote ADR-005.

**What the team has to check:** the measurements of AT-11 and AT-13 should be repeated by a second member, and the author must be able to explain what INT8 and calibration are.

## 28 December 2026, web page
**Tool:** Claude Code, model Claude Opus 5.6.

**Prompts (original, Russian):** "так давай определимся нам нужен бекенд?", "сделай тогда фронт".

**What the tool did**
- wrote app/static/index.html;
- added the progress, the CSV file, the page and the deletion of old files to app/main.py, app/jobs.py and app/cv_pipeline.py;
- changed the format of the saved video to H.264, because browsers did not play the old one;
- added 7 tests, wrote ADR-006 and changed the README and the requirements;
- checked the page in a browser with a dashcam video of 2 minutes, with wrong files and at the width of a phone.

**What the team has to check:** repeat AT-10 in Chrome, and be able to explain the JavaScript of the page.

## 1-2 January 2027, YOLO11n and models for the phone (RSR-33, RSR-36)
**Tool:** Claude, model Claude Opus 5.6.

**Prompts (original, Russian):** the messages of A. Kassenov about YOLO11n, 15 FPS and YouTrack with the text "Такое задание ко мне"; a screenshot of the YouTrack tasks; the archive with the results of the training.

**What the tool did**
- wrote rtsd_yolo11n/notebooks/YOLO11n_Kaggle.ipynb and tested it on artificial data;
- added a second training run at 640 px and the comparison by sign size, which were not in the task;
- exported YOLO11s and the speed reader to TFLite and compared them with PyTorch on sample frames;
- wrote rtsd_yolo11n/README.md, rtsd_yolo11n/report/yolo11n_section.tex, mobile_models/README.md and mobile_models/export_models.py.

**What the team did:** S. Atalykov ran the training on Kaggle (GPU T4 x2).

**What the team has to check:** the numbers in both README files against rtsd_yolo11n/results, and the recommendation to use YOLO11n at 960 px on a real phone.
