"""Turns tracked signs into driver warnings (FR-05, FR-06, BR-01 to BR-03, BR-06). No dependency on YOLO or OpenCV."""
from dataclasses import dataclass, field

from app.domain import Warning, make_label
from app.signs import SPEED_LIMIT

MIN_CONFIDENCE = 0.35  # threshold of the detector, chosen on the RTSD validation set (rtsd_yolo11s/results/results.csv)


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    votes: dict = field(default_factory=dict)  # sign -> list of confidences
    speed: int | None = None
    label: str | None = None                   # what the sign was decided to be, None while it is not decided
    given: set = field(default_factory=set)    # all labels that were decided for this track


class TrackVotingRules:
    """One warning per physical sign, decided by several frames.

    min_confidence: weaker detections only help the tracker, they do not count here (BR-01)
    min_hits:       detections of a track that are needed before a decision (BR-01)
    min_share:      share of the summed confidence that the best class must have (BR-02)
    repeat_gap_s:   the same sign on a new track within this time after it was last seen is not repeated (BR-03)
    lost_after_s:   a speed limit without a readable number waits until it is out of sight for this time (BR-06)

    A far sign can look like another one. If the votes change when it comes closer, the correct warning follows (BR-07).
    """

    def __init__(self, min_hits=3, min_share=0.6, repeat_gap_s=2.0, min_confidence=MIN_CONFIDENCE, lost_after_s=1.0):
        self.min_hits, self.min_share, self.repeat_gap_s = min_hits, min_share, repeat_gap_s
        self.min_confidence, self.lost_after_s = min_confidence, lost_after_s
        self._tracks = {}
        self._warned_seen = {}  # label -> last time a warned sign with this label was visible

    def update(self, time_s, signs):
        """Process one frame and return the list of new warnings."""
        new = []
        for s in signs:
            if s.confidence < self.min_confidence:
                if s.track_id in self._tracks:
                    self._tracks[s.track_id].last_seen = time_s
                continue
            track = self._tracks.setdefault(s.track_id, _Track(time_s, time_s))
            track.last_seen = time_s
            track.votes.setdefault(s.sign, []).append(s.confidence)
            if s.speed is not None:
                track.speed = s.speed
            new += self._decide(time_s, s.track_id, track)
            if track.label:
                self._warned_seen[track.label] = time_s
        return new + self._decide_lost(time_s, self.lost_after_s)

    def finish(self, time_s):
        """End of the video: decide the speed limits that still wait for a number."""
        return self._decide_lost(time_s, 0)

    def _decide_lost(self, time_s, gap_s):
        new = []
        for track_id, track in self._tracks.items():
            if not track.label and time_s - track.last_seen >= gap_s:
                new += self._decide(time_s, track_id, track, lost=True)
        return new

    def _decide(self, time_s, track_id, track, lost=False):
        """Returns a list with one warning or an empty list."""
        sign = max(track.votes, key=lambda s: sum(track.votes[s]))
        votes, every = track.votes[sign], [c for v in track.votes.values() for c in v]
        if len(every) < self.min_hits or sum(votes) / sum(every) < self.min_share:
            return []
        speed = track.speed if sign == SPEED_LIMIT else None
        if sign == SPEED_LIMIT and speed is None and not lost:
            return []  # the sign is still coming closer, so the number may become readable
        track.label = make_label(sign, speed)
        if track.label in track.given:
            return []
        track.given.add(track.label)
        repeated = self._seen_before(track)
        self._warned_seen[track.label] = track.last_seen
        if repeated:
            return []
        return [Warning(round(time_s, 3), round(track.first_seen, 3), track.label, round(sum(votes) / len(votes), 3), track_id)]

    def _seen_before(self, track):
        """BR-03. A speed limit without a number also counts as a repeat of a speed limit with a number."""
        same = [t for label, t in self._warned_seen.items()
                if label == track.label or (track.label == SPEED_LIMIT and label.startswith(SPEED_LIMIT))]
        return any(track.first_seen - t <= self.repeat_gap_s for t in same)


class FrameByFrameRules:
    """The PA1 baseline: warn when a class is in this frame and was not in the previous one."""

    def __init__(self, min_confidence=MIN_CONFIDENCE):
        self.min_confidence = min_confidence
        self._previous = set()

    def update(self, time_s, signs):
        best = {}
        for s in signs:
            if s.confidence >= self.min_confidence and (s.sign not in best or s.confidence > best[s.sign].confidence):
                best[s.sign] = s
        new = [Warning(round(time_s, 3), round(time_s, 3), s.label, round(s.confidence, 3), s.track_id)
               for sign, s in best.items() if sign not in self._previous]
        self._previous = set(best)
        return new

    def finish(self, time_s):
        return []
