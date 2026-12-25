from app.domain import TrackedSign
from app.warning_rules import FrameByFrameRules, TrackVotingRules


def run(rules, frames, fps=10):
    """frames: for each frame a list of (track_id, sign, confidence)."""
    out = []
    for i, frame in enumerate(frames):
        out += rules.update(i / fps, [TrackedSign(t, s, c, (0, 0, 1, 1)) for t, s, c in frame])
    return out


def test_one_sign_gives_one_warning():
    w = run(TrackVotingRules(), [[(1, "Stop", 0.9)]] * 20)
    assert [(x.sign, x.time_s, x.first_seen_s) for x in w] == [("Stop", 0.2, 0.0)]


def test_single_false_detection_gives_no_warning():
    assert run(TrackVotingRules(), [[(1, "Stop", 0.9)], [(1, "Stop", 0.9)], [], []]) == []


def test_class_is_decided_by_voting():
    frames = [[(1, "Speed Limit 80", 0.8)], [(1, "Speed Limit 30", 0.4)], [(1, "Speed Limit 80", 0.8)]]
    assert [x.sign for x in run(TrackVotingRules(), frames)] == ["Speed Limit 80"]


def test_no_warning_while_classes_disagree():
    frames = [[(1, "Speed Limit 80", 0.5)], [(1, "Speed Limit 30", 0.8)], [(1, "Speed Limit 80", 0.5)]]
    assert run(TrackVotingRules(), frames) == []


def test_lost_track_does_not_repeat_the_warning():
    frames = [[(1, "Stop", 0.9)]] * 5 + [[]] * 5 + [[(2, "Stop", 0.9)]] * 5
    assert len(run(TrackVotingRules(), frames)) == 1


def test_same_sign_later_is_a_new_warning():
    frames = [[(1, "Stop", 0.9)]] * 5 + [[]] * 30 + [[(2, "Stop", 0.9)]] * 5
    assert len(run(TrackVotingRules(), frames)) == 2


def test_two_different_signs_in_one_frame():
    w = run(TrackVotingRules(), [[(1, "Stop", 0.9), (2, "Give Way", 0.8)]] * 5)
    assert {x.sign for x in w} == {"Stop", "Give Way"}


def test_baseline_repeats_the_warning_after_a_gap():
    frames = [[(1, "Stop", 0.9)], [], [(1, "Stop", 0.9)], [], [(1, "Stop", 0.9)]]
    assert len(run(FrameByFrameRules(), frames)) == 3
    assert len(run(TrackVotingRules(), frames)) == 1
