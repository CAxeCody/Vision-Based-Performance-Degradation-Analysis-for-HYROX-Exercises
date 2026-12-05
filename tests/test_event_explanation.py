"""Phase-specific timing, unavailable evidence and replay boundaries for the athlete report."""
import copy

import pytest

from hyrox.aqa.event_explanation import ascent_observation, summarize_postures
from hyrox.aqa.receiving_feedback import present_receiving


def case_and_checked(body=(9, 10), hands=(12, 13), held=()):
    def event(frames):
        return (dict(status="uncertain", frame_interval=None, time_interval_s=None) if frames is None else
                dict(status="observed", frame_interval=list(frames), time_interval_s=[f/10 for f in frames]))
    case = dict(plan=dict(rep_id=2, reference_rep_id=1, target_bottom_frame=8),
                media=dict(target_cells={f"T{i}":i for i in range(5,20)},
                    windows=dict(target=dict(rep_start_frame=6,rep_end_frame=17)),
                    frame_timestamps_s={str(i):i/10 for i in range(4,21)}))
    events = dict(receive=event(None),descent=event(None),rise_settled=event(body),arm_rise=event(hands))
    role = dict(view_status="usable",events=events,upright_ball_held_frames=list(held))
    checked = dict(accepted=True,estimator_kind="single_frame_posture_transitions",
                   roles=dict(target=role,reference=dict(view_status="usable")))
    return case,checked


@pytest.mark.parametrize("body,hands,status,signed", [
    ((9,10),(12,13),"body_marker_first",(.2,.4)),
    ((12,13),(9,10),"hands_marker_first",(-.4,-.2)),
    ((9,10),(10,11),"overlapping_brackets",(0,.2)),
    ((9,12),(10,11),"overlapping_brackets",(-.2,.2)),
])
def test_bracket_order_uses_only_the_two_ascent_markers(body,hands,status,signed):
    case, checked = case_and_checked(body,hands)
    before = copy.deepcopy(checked)
    plain = ascent_observation(case,checked)
    assert plain["status"] == status and plain["interval_s"] == pytest.approx(signed)
    assert plain["evidence_frames"] == sorted(set(body+hands))
    assert plain["action"] is None and plain["technical_fault"] is False
    assert before == checked
    checked["roles"]["target"]["upright_ball_held_frames"] = [5,6,7,10,11]
    new = summarize_postures(case,checked)
    row, = [r for r in new["observations"] if r["question"] == "rise_arm"]
    assert ascent_observation(case,checked) == plain and row["interval_s"] == plain["interval_s"]
    assert "upright hold" not in row["observation"] and "pause" not in row["observation"]
    assert "above the head" in row["observation"] and new["action"] is None


@pytest.mark.parametrize("body,hands,usable", [
    (None,(12,13),"arm_rise"),((9,10),None,"rise_settled"),
    ((7,9),(12,13),"arm_rise"),((9,10),(16,17),"rise_settled"),
    (None,None,None),
])
def test_partial_evidence_and_intervals_reaching_another_phase(body,hands,usable):
    case, checked = case_and_checked(body,hands)
    row = ascent_observation(case,checked)
    assert row["interval_s"] is None and row["action"] is None
    if usable:
        assert list(row["markers"]) == [usable] and row["status"] == "one_marker"
        lo, hi = row["replay_s"]
        a, b = row["markers"][usable]["time_s"]
        assert .8 <= lo <= a < b <= hi <= 1.6
    else:
        assert row["markers"] == {} and row["replay_s"] is None and row["status"] == "unverified"


def test_bad_evidence_cannot_move_video_clock_or_introduce_a_reference_marker():
    case, checked = case_and_checked()
    bad = copy.deepcopy(checked)
    bad["roles"]["target"]["events"]["arm_rise"]["time_interval_s"][0] += 1.0
    with pytest.raises(ValueError,match="times"):
        ascent_observation(case,bad)
    del case["media"]["target_cells"]["T12"]
    with pytest.raises(ValueError,match="target samples"):
        ascent_observation(case,checked)


def test_missing_reference_and_detection_error_do_not_show_replay():
    case, checked = case_and_checked()
    checked["roles"]["reference"]["view_status"] = "occluded"
    assert ascent_observation(case,checked)["markers"] == {}
    checked["roles"]["target"]["view_status"] = "wrong_person"
    assert ascent_observation(case,checked)["status"] == "detection_error"
    refused = ascent_observation(case,dict(accepted=False,errors=["reference: impossible order"]))
    assert not refused["markers"] and "Reference Rep 1" in refused["observation"]


def test_saved_postures_do_not_authorize_an_arm_only_correction():
    case, checked = case_and_checked()
    original = dict(rep_id=2, screen=dict(accepted=True, pattern="separate_rise_and_arm_motion",
        status="provisional", action="Do the exercise differently.", next_check="Check movement.",
        reference_frames=[1],target_frames=[8]))
    note = dict(state="unresolved",title="Receiving unclear",reason="Insufficient evidence.",
        bend=None,receipt=None,upright_overlap=None,player_intervals_s={},ascent=ascent_observation(case,checked))
    row, = present_receiving([case["plan"]],[original],{2:note})
    assert row["screen"]["action"] is None and row["ascent_evidence"]["status"] == "body_marker_first"
    assert row["raw_selector_pattern"] == "separate_rise_and_arm_motion" and original["screen"]["action"]
    assert "ascent" not in row["receiving_evidence"]
    original["screen"]["status"] = "detection_error"
    blocked, = present_receiving([case["plan"]],[original],{2:note})
    assert "ascent_evidence" not in blocked
