from dataclasses import dataclass


def make_label(sign, speed):
    """Text of a warning: the sign and, for a speed limit that was read, the number."""
    return sign if speed is None else f"{sign} {speed}"


@dataclass(frozen=True)
class TrackedSign:
    """One sign in one frame. track_id is the same for the same physical sign while the tracker follows it."""
    track_id: int
    sign: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels
    speed: int | None = None  # number on a speed limit sign, read from all frames of the track so far

    @property
    def label(self):
        return make_label(self.sign, self.speed)


@dataclass(frozen=True)
class Warning:
    time_s: float        # when the warning is given
    first_seen_s: float  # when the sign was first detected
    sign: str            # for example "Stop" or "Speed Limit 60"
    confidence: float    # mean confidence of the winning class
    track_id: int
