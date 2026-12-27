"""Make the INT8 version of the detector, which is about 2.5 times faster on the CPU (docs/adr/ADR-005.md).

The result is already in the repository, so this is only needed after a new training. NNCF needs an older networkx than
the application, so install it in a separate environment: pip install -r requirements.txt, then pip install nncf==3.5.0

    python src/data/download_rtsd_test.py --calibration     # 300 validation frames, never the test frames
    python -m app.export_model                              # the normal OpenVINO model
    python poc/quantize_model.py
    python -m poc.check_yolo11s accuracy D                  # always measure the accuracy again
"""
import shutil
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov

SOURCE = Path("models/best_544x960_openvino_model")
TARGET = Path("rtsd_yolo11s/models/best_544x960_int8_openvino_model")
FRAMES = Path("data/rtsd_calib")
HEIGHT, WIDTH = 544, 960


def prepare(path):
    """The same steps as in Ultralytics: resize, grey borders, RGB, values from 0 to 1."""
    image = cv2.imread(str(path))
    scale = min(HEIGHT / image.shape[0], WIDTH / image.shape[1])
    w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    x, y = (WIDTH - w) // 2, (HEIGHT - h) // 2
    canvas = np.full((HEIGHT, WIDTH, 3), 114, np.uint8)
    canvas[y:y + h, x:x + w] = cv2.resize(image, (w, h))
    return canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255


if __name__ == "__main__":
    files = sorted(FRAMES.glob("*.jpg"))
    model = ov.Core().read_model(next(SOURCE.glob("*.xml")))
    # Layer 23 turns the output into box coordinates. With INT8 numbers there, boxes were shifted and precision fell from
    # 90% to 64%, so its own operations and the dfl part stay in full precision. The convolutions before it are converted.
    keep = nncf.IgnoredScope(patterns=[r"__module\.model\.23/.*", r"__module\.model\.23\.dfl.*"])
    small = nncf.quantize(model, nncf.Dataset(files, prepare), preset=nncf.QuantizationPreset.MIXED,
                          subset_size=len(files), ignored_scope=keep)
    TARGET.mkdir(parents=True, exist_ok=True)
    ov.save_model(small, TARGET / "best.xml")
    shutil.copy(SOURCE / "metadata.yaml", TARGET)
    print(f"{TARGET}, calibrated with {len(files)} frames")
