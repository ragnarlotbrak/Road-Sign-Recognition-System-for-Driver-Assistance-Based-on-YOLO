"""Reads the number on speed limit signs. One frame can be wrong, so the frames of a track are added up."""


def square_crop(frame, box, margin=0.1):
    """The sign as a square with a margin of 10%, the same crop as in the training of the reader."""
    x1, y1, x2, y2 = box
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    cx, cy, (h, w) = (x1 + x2) / 2, (y1 + y2) / 2, frame.shape[:2]
    return frame[int(max(0, cy - half)):int(min(h, cy + half)), int(max(0, cx - half)):int(min(w, cx + half))]


class SpeedReader:
    """classify: function that takes a list of crops and returns one row of probabilities per crop
    values:    the number that belongs to each column, for example [100, 110, 20, ...]
    min_px:    smaller signs are not read. Below 20 px the reader was wrong in 12 of 17 test photos (speed_test.csv)
    min_reads: frames that are needed before a number is given
    min_share: mean probability that the best number must have. Below it the answer is None and not a guess
    """

    def __init__(self, classify, values, min_px=20, min_reads=3, min_share=0.6):
        self._classify, self._values = classify, values
        self.min_px, self.min_reads, self.min_share = min_px, min_reads, min_share
        self.reset()

    def reset(self):
        self._sums = {}  # track id -> (sum of probabilities x width, sum of widths, number of frames)

    def read(self, frame, boxes):
        """boxes: {track id: box} of the speed limit signs in this frame. Returns {track id: number or None}."""
        readable = [t for t, (x1, y1, x2, y2) in boxes.items() if min(x2 - x1, y2 - y1) >= self.min_px]
        if readable:
            for t, row in zip(readable, self._classify([square_crop(frame, boxes[t]) for t in readable])):
                width = boxes[t][2] - boxes[t][0]  # digits are clearer on a larger sign, so it weighs more
                total, weight, reads = self._sums.get(t, (0, 0, 0))
                self._sums[t] = (total + row * width, weight + width, reads + 1)
        return {t: self._value(t) for t in boxes}

    def _value(self, track_id):
        total, weight, reads = self._sums.get(track_id, (0, 0, 0))
        if reads < self.min_reads:
            return None
        share = total / weight
        best = int(share.argmax())
        return self._values[best] if share[best] >= self.min_share else None
