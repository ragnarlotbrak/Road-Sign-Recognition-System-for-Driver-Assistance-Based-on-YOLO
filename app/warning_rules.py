"""Turns tracked signs into driver warnings (FR-05, FR-06, BR-01 to BR-03). Has no dependency on YOLO or OpenCV."""
from dataclasses import dataclass, field

from app.domain import Warning


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    votes: dict = field(default_factory=dict)  # sign -> list of confidences
    decided: bool = False


class TrackVotingRules:
    """One warning per physical sign, decided by several frames.

    min_hits:     detections of a track that are needed before a decision (BR-01)
    min_share:    share of the summed confidence that the best class must have (BR-02)
    repeat_gap_s: the same sign on a new track within this time after it was last seen is not repeated (BR-03)
    """

    def __init__(self, min_hits=3, min_share=0.6, repeat_gap_s=2.0):
        self.min_hits, self.min_share, self.repeat_gap_s = min_hits, min_share, repeat_gap_s
        self._tracks = {}
        self._warned_seen = {}  # sign -> last time a warned sign of this class was visible

    def update(self, time_s, signs):
        """Process one frame and return the list of new warnings."""
        new = []
        for s in signs:
            track = self._tracks.setdefault(s.track_id, _Track(time_s, time_s))
            track.last_seen = time_s
            track.votes.setdefault(s.sign, []).append(s.confidence)
            if not track.decided:
                warning = self._decide(time_s, s.track_id, track)
                if warning:
                    new.append(warning)
            else:
                self._warned_seen[self._winner(track)] = time_s
        return new

    @staticmethod
    def _winner(track):
        return max(track.votes, key=lambda sign: sum(track.votes[sign]))

    def _decide(self, time_s, track_id, track):
        if sum(len(v) for v in track.votes.values()) < self.min_hits:
            return None
        sign = self._winner(track)
        total = sum(sum(v) for v in track.votes.values())
        if sum(track.votes[sign]) / total < self.min_share:
            return None
        track.decided = True
        last = self._warned_seen.get(sign)
        self._warned_seen[sign] = time_s
        if last is not None and track.first_seen - last <= self.repeat_gap_s:
            return None
        votes = track.votes[sign]
        return Warning(round(time_s, 3), round(track.first_seen, 3), sign, round(sum(votes) / len(votes), 3), track_id)


class FrameByFrameRules:
    """The PA1 baseline: warn when a class is in this frame and was not in the previous one."""

    def __init__(self):
        self._previous = set()

    def update(self, time_s, signs):
        best = {}
        for s in signs:
            if s.sign not in best or s.confidence > best[s.sign].confidence:
                best[s.sign] = s
        new = [Warning(round(time_s, 3), round(time_s, 3), s.sign, round(s.confidence, 3), s.track_id)
               for sign, s in best.items() if sign not in self._previous]
        self._previous = set(best)
        return new
