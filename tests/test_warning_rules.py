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
    frames = [[(1, "No Stopping", 0.8)], [(1, "No Parking", 0.4)], [(1, "No Stopping", 0.8)]]
    assert [x.sign for x in run(TrackVotingRules(), frames)] == ["No Stopping"]


def test_no_warning_while_classes_disagree():
    frames = [[(1, "No Stopping", 0.5)], [(1, "No Parking", 0.8)], [(1, "No Stopping", 0.5)]]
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


def run_speed(speeds, rules=None, fps=10, tail=0, track_id=1, start=0):
    """One speed limit sign. speeds: the number that is known in each frame, None while it cannot be read."""
    rules = rules or TrackVotingRules()
    out = []
    for i, speed in enumerate(speeds):
        out += rules.update((start + i) / fps, [TrackedSign(track_id, "Speed Limit", 0.9, (0, 0, 1, 1), speed)])
    for i in range(tail):
        out += rules.update((start + len(speeds) + i) / fps, [])
    return out


def test_speed_limit_waits_for_the_number():
    assert [(x.sign, x.time_s) for x in run_speed([None] * 5 + [60] * 5)] == [("Speed Limit 60", 0.5)]


def test_speed_limit_without_a_number_is_given_once_when_the_sign_is_gone():
    w = run_speed([None] * 5, tail=30)  # last seen at 0.4 s, lost after 1.0 s
    assert [x.sign for x in w] == ["Speed Limit"]
    assert 1.4 <= w[0].time_s <= 1.5


def test_speed_limit_without_a_number_at_the_end_of_the_video():
    rules = TrackVotingRules()
    assert run_speed([None] * 5, rules) == []
    assert [x.sign for x in rules.finish(0.5)] == ["Speed Limit"]
    assert rules.finish(0.5) == []


def test_two_different_limits_give_two_warnings():
    rules = TrackVotingRules()
    w = run_speed([60] * 5, rules) + run_speed([40] * 5, rules, track_id=2, start=5)
    assert [x.sign for x in w] == ["Speed Limit 60", "Speed Limit 40"]


def test_lost_speed_limit_without_a_number_does_not_repeat_the_one_with_a_number():
    rules = TrackVotingRules()
    w = run_speed([60] * 5, rules) + run_speed([None] * 5, rules, track_id=2, start=8, tail=30)
    assert [x.sign for x in w] == ["Speed Limit 60"]


def test_weak_detections_give_no_warning():
    """BR-01: the tracker also returns boxes from confidence 0.1, they are not enough for a warning."""
    assert run(TrackVotingRules(), [[(1, "Stop", 0.3)]] * 20) == []
    assert run(TrackVotingRules(), [[(1, "Stop", 0.3)]] * 20 + [[(1, "Stop", 0.4)]] * 2) == []
    assert run(FrameByFrameRules(), [[(1, "Stop", 0.3)]] * 20) == []


def test_wrong_class_from_far_away_is_corrected():
    """BR-07. Seen on a real video: No Stopping looked like Pass Obstacle for the first 0.3 s."""
    frames = [[(1, "Pass Obstacle", 0.6)]] * 4 + [[(1, "No Stopping", 0.9)]] * 20
    assert [x.sign for x in run(TrackVotingRules(), frames)] == ["Pass Obstacle", "No Stopping"]


def test_changing_votes_do_not_repeat_a_warning():
    frames = [[(1, "Stop", 0.9)]] * 3 + [[(1, "No Entry", 0.9)]] * 10 + [[(1, "Stop", 0.9)]] * 30
    assert [x.sign for x in run(TrackVotingRules(), frames)] == ["Stop", "No Entry"]
