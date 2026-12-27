# SRS, PA2

## Functional requirements
| Id | Requirement | Acceptance criterion | Priority | Component | Tests |
|---|---|---|---|---|---|
| FR-01 | The system shall accept a video file (MP4, AVI, MOV) of up to 300 MB and return a job identifier. | HTTP 202 with an id for a valid file | Must | Web API | AT-01, AT-06 |
| FR-02 | The system shall accept a single JPG or PNG image and return the signs found in it. | The labelled class is returned for 5 of 5 clear check images | Should | Web API, Detector | AT-09 |
| FR-03 | The system shall detect signs of the 20 project classes in each frame. The list is in app/signs.py. | All 20 class names are present in the model used | Must | Detector | AT-01, AT-12 |
| FR-04 | The system shall give one physical sign the same track identifier while it is visible. | On the demo video the sign has one identifier | Must | Tracker | AT-01 |
| FR-05 | The system shall decide the class of a sign from several frames (BR-01, BR-02). | No Stopping, No Parking, No Stopping in three frames give one warning No Stopping | Must | Warning rules | AT-03 |
| FR-06 | The system shall give one warning per physical sign (BR-03), and a second one only to correct the class (BR-07). | 20 frames of one sign give exactly 1 warning | Must | Warning rules | AT-02, AT-04, AT-05, AT-22 |
| FR-07 | The system shall show the job status and a list of warnings with time, sign and confidence. | Every warning has all three values | Must | Web API, Web page | AT-01, AT-10 |
| FR-08 | The system shall provide the processed video with marked signs. | The number of frames equals the input | Must | Video pipeline, Web page | AT-01, AT-10 |
| FR-09 | The system shall export the list of warnings as CSV. | The file has the same rows as the page | Could | Web API | AT-19 |
| FR-10 | The system shall answer a damaged, empty, too large or wrong file with a clear message and keep working. | Codes 400, 413, 415 or status failed; the next valid video is processed | Must | Web API, Job queue | AT-06, AT-07 |
| FR-11 | The system shall report which model was used and whether it is a placeholder without the 20 classes. | The field placeholder_model is true for COCO weights | Should | Detector, Web API | AT-18 |
| FR-12 | The system shall read the number on a speed limit sign and show it in the warning. If the number is not certain, it shall not guess (BR-06). | A sign 40 gives "Speed Limit 40"; an unreadable sign gives "Speed Limit" | Must | Speed reader, Warning rules | AT-20, AT-21 |

## Business rules
| Id | Rule |
|---|---|
| BR-01 | A decision needs at least 3 detections of the same track with confidence of 0.35 or more. Weaker detections only help the tracker. |
| BR-02 | The winning class must have at least 60% of the summed confidence of the track. Until then no warning is given. |
| BR-03 | The same class on a new track is not repeated if the previous sign of this class was seen 2.0 s ago or less. Speed limits with different numbers are different signs. |
| BR-04 | Only the 20 project classes can produce a warning. Other objects are ignored. |
| BR-05 | The system says which sign was seen. It never says that the driver is speeding, and the page states that it is a prototype and not a safety device. |
| BR-06 | The number of a speed limit is taken from at least 3 frames where the sign is 20 px or larger. The mean probability, weighted by the width of the sign, must be at least 0.6. Without a number the warning is given when the sign is out of sight for 1.0 s. |
| BR-07 | If the class of a sign changes when it comes closer, the correct warning is given as well. The same warning is never repeated for one track. |

## Non-functional, security and privacy requirements
| Id | Quality | Criterion | Priority | Component | Tests |
|---|---|---|---|---|---|
| NFR-01 | Model speed on the i5-11400H CPU, batch 1, with pre and post processing | 33.3 ms or less (30 FPS) in each of three runs | Must | Detector | AT-11 |
| NFR-02 | Accuracy after optimisation on the 727 test images | mAP@0.5 at least 0.879 (loss of 0.01 or less) | Must | Detector | AT-12 |
| NFR-03 | Speed of the whole chain without saving the video | 1 minute of 30 FPS video in 60 s or less | Must | Video pipeline | AT-13 |
| NFR-04 | Event recall on our test videos | At least 0.80 and above the baseline | Must | Tracker, Warning rules | AT-14 |
| NFR-05 | Warning precision on our test videos | At least 0.85 and above the baseline | Must | Warning rules | AT-14 |
| NFR-06 | Delay from the first correct detection to the warning | Median of 0.5 s or less | Must | Warning rules | AT-15 |
| NFR-07 | Automated tests | All tests pass on every pull request | Must | All | AT-06, AT-07 |
| NFR-08 | Installation from the README on a clean Windows machine | 30 minutes or less, no undocumented step | Should | All | AT-16 |
| SEC-01 | The file name sent by the client is never used as a path | No file is created outside the upload folder | Must | Web API, Job queue | AT-08 |
| SEC-02 | File type and size are limited before processing | Codes 415 and 413; the partial file is removed | Must | Web API | AT-06 |
| SEC-03 | Videos are not kept longer than needed | Upload deleted after processing, result deleted within 24 h | Must | Job queue | AT-08, AT-17 |
| SEC-04 | Road videos with faces or plates are not published and not stored in Git | No video in the repository; figures are blurred | Must | Data | AT-17 |
| SEC-05 | Internal errors are not shown to the user | General message; details only in the log | Should | Job queue | AT-07 |

## Acceptance tests
| Id | Scenario | Input | Expected result | Status |
|---|---|---|---|---|
| AT-01 | Core scenario | Demo video, 8 s, one drawn STOP sign visible from 2 s to 6 s; upload through the API | Status done, exactly one Stop warning between 2 s and 6 s, result video has 240 frames | Passed with the trained model |
| AT-02 | One sign, one warning | One track of Stop in 20 frames; two different signs in 5 frames | 1 warning; 2 warnings | Passed |
| AT-03 | Class voting | No Stopping, No Parking, No Stopping in one track; then a track where no class reaches 60% | Warning No Stopping; no warning | Passed |
| AT-04 | No repeat after a lost track | Sign lost for 0.5 s and found with a new identifier | 1 warning in total | Passed |
| AT-05 | The same class later | Second Stop sign 3 s after the first one | 2 warnings | Passed |
| AT-06 | Wrong input | TXT file; empty MP4; file over the limit | 415; 400; 413 and no file left on disk | Passed |
| AT-07 | Damaged video | 3,000 bytes of text named road.mp4, then a valid video | First job failed with a clear message, second job done | Passed |
| AT-08 | Unsafe file name | Upload named ../../evil.mp4 | Processed under a server name, nothing written outside, upload deleted | Passed |
| AT-09 | Image upload | 5 clear images of 5 classes | The labelled class for each image | Planned |
| AT-10 | Web page | A person uploads the demo video in Chrome | Status, table with one row and playable video | Passed in a Chromium browser, checked by the AI tool. A person has to repeat it in Chrome |
| AT-11 | Model speed | PoC-1 protocol: 199 frames, 3 runs, i5-11400H | Mean of 33.3 ms or less in each run | Passed with YOLO11s INT8: 28.9, 28.0, 29.6 ms, 198 frames (ADR-005) |
| AT-12 | Accuracy after optimisation | 727 test images, PyTorch and OpenVINO, 640x640 and 384x640 | mAP@0.5 of at least 0.879 and detections agree | Not valid for YOLO11s, the 727 images have other classes. Measured on 1,799 RTSD frames instead: 0.943 for PyTorch and OpenVINO at 544x960, 0.941 for INT8 (loss 0.002), 0.896 at 384x640. The team has to set a new limit |
| AT-13 | Speed of the chain | Dashcam video of 120 s, no saving, 3 runs | At least 30 frames per second of processing | Passed with YOLO11s INT8: 33.9, 33.9, 33.7 on the CPU, 57.0, 60.5, 60.3 on the RTX 3050 (ADR-005) |
| AT-14 | Events | Own test videos, at least 50 labelled events, both systems | Recall 0.80, precision 0.85, both above the baseline | Planned |
| AT-15 | Delay | Same videos, times from the event log | Median of 0.5 s or less | Planned |
| AT-16 | Clean installation | Another member follows the README on a clean machine | Works in 30 minutes or less | Planned |
| AT-17 | Data retention | Result older than 24 h; list of files tracked by Git | Result deleted; no video tracked | Passed: old files of the server are deleted every hour while it runs, no video is tracked |
| AT-18 | Model label | Start with COCO weights, then with the trained model | placeholder_model is true, then false | Passed |
| AT-19 | CSV export | Demo video | 1 data row equal to the page | Passed |
| AT-20 | Number on a speed limit | Demo video with a drawn sign 40; real dashcam video with a sign 40 | One warning Speed Limit 40 | Passed |
| AT-21 | Uncertain number | Probabilities 0.5, 0.4, 0.1 in every frame; a sign smaller than 20 px | No number, one warning Speed Limit | Passed |
| AT-22 | Correction | Pass Obstacle in 4 frames, then No Stopping in 20 frames of one track | Warnings Pass Obstacle and No Stopping, each once | Passed |
