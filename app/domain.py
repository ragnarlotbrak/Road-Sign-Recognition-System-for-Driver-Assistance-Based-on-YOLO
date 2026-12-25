from dataclasses import dataclass


@dataclass(frozen=True)
class TrackedSign:
    """One sign in one frame. track_id is the same for the same physical sign while the tracker follows it."""
    track_id: int
    sign: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Warning:
    time_s: float        # when the warning is given
    first_seen_s: float  # when the sign was first detected
    sign: str
    confidence: float    # mean confidence of the winning class
    track_id: int
