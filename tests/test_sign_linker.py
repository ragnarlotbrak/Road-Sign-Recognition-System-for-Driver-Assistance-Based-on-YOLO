import numpy as np

from app.detector import SignLinker

SHAPE = (720, 1280)


def rows(*boxes, confidence=0.8):
    return np.array([[*box, confidence, 0] for box in boxes], np.float32).reshape(-1, 6)


def ids(steps, **options):
    linker = SignLinker(**options)
    return [[track_id for track_id, _ in linker.link(step, SHAPE)] for step in steps]


def moving(step, size=24, frames=8):
    return [rows((600 + step * i, 200, 600 + step * i + size, 200 + size)) for i in range(frames)]


def test_fast_small_sign_keeps_its_number():
    """Regression: on a real video a clear sign that moved half of its width per frame gave no warning."""
    seen = [i for step in ids(moving(step=16)) for i in step]
    assert len(seen) >= 7 and len(set(seen)) == 1


def test_fast_sign_was_lost_with_the_original_boxes():
    assert sum(map(len, ids(moving(step=16), scale=1.0))) < 3


def test_two_signs_side_by_side_stay_separate():
    steps = [rows((600 + 5 * i, 200, 630 + 5 * i, 230), (640 + 5 * i, 200, 670 + 5 * i, 230)) for i in range(8)]
    seen = ids(steps)
    assert all(step == seen[1] for step in seen[1:]) and len(set(seen[1])) == 2


def test_original_box_is_returned():
    linker, steps = SignLinker(), moving(step=5)
    linker.link(steps[0], SHAPE)
    [(_, row)] = linker.link(steps[1], SHAPE)
    assert steps[1][row][:4].tolist() == [605, 200, 629, 224]


def test_empty_frame():
    assert ids([rows(), rows()]) == [[], []]
