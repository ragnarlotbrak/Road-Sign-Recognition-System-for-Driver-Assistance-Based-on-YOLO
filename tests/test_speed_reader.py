import numpy as np

from app.speed_reader import SpeedReader, square_crop

FRAME = np.zeros((720, 1280, 3), np.uint8)
VALUES = [40, 60, 80]


def read_all(rows, boxes, **options):
    """Feeds one sign frame by frame. rows: probabilities that the network gives for each frame."""
    answers = iter(rows)
    reader = SpeedReader(lambda crops: [np.array(next(answers)) for _ in crops], VALUES, **options)
    return [reader.read(FRAME, {1: box})[1] for box in boxes]


def box(size):
    return (100, 100, 100 + size, 100 + size)


def test_number_is_given_after_three_frames():
    assert read_all([[0, 1, 0]] * 4, [box(40)] * 4) == [None, None, 60, 60]


def test_uncertain_number_is_not_guessed():
    assert read_all([[0.5, 0.4, 0.1]] * 5, [box(40)] * 5) == [None] * 5


def test_small_sign_is_not_read():
    assert read_all([], [box(19)] * 5) == [None] * 5


def test_larger_sign_weighs_more():
    """Two wrong answers from far away do not win against two correct answers from near."""
    rows = [[0.9, 0.1, 0], [0.9, 0.1, 0], [0, 0, 1], [0, 0, 1]]
    assert read_all(rows, [box(20), box(20), box(60), box(60)])[-1] == 80


def test_two_signs_are_read_separately():
    reader = SpeedReader(lambda crops: [np.eye(3)[0], np.eye(3)[2]], VALUES)
    for _ in range(3):
        answer = reader.read(FRAME, {1: box(40), 2: box(50)})
    assert answer == {1: 40, 2: 80}


def test_reset_forgets_the_previous_video():
    reader = SpeedReader(lambda crops: [np.eye(3)[0]], VALUES)
    for _ in range(3):
        reader.read(FRAME, {1: box(40)})
    reader.reset()
    assert reader.read(FRAME, {1: box(40)}) == {1: None}


def test_crop_is_square_and_stays_inside_the_frame():
    assert square_crop(FRAME, (100, 100, 150, 140)).shape[:2] == (60, 60)
    assert square_crop(FRAME, (1250, 0, 1280, 30)).size > 0
