"""Tests for the source-bound receiving replay and its uncertainty policy."""
import copy
from pathlib import Path
import pytest

from review_wall_ball_receiving import receiving_evidence, render


def example():
    frames=list(range(21))
    pts=[100+i/10 for i in frames]
    window=dict(start_frame=0,end_frame=21,rep_start_frame=0,rep_end_frame=21)
    media=dict(rep_id=2,reference_rep_id=1,source_sha256="a"*64,windows={"target":window,"reference":window},
               target_cells={f"T{i}":i for i in frames},reference_cells={f"R{i}":i for i in frames},
               frame_timestamps_s={str(i):i/10 for i in frames})
    c=dict(case_id="s:R2",source_group_id="s",plan=dict(rep_id=2,reference_rep_id=1,source_sha256="a"*64,
            target_bottom_frame=16),media=media)
    checked=dict(accepted=True,estimator_kind="single_frame_posture_transitions",
        roles=dict(target=dict(view_status="usable",events=dict(receive=dict(status="observed",frame_interval=[1,2]),
                    descent=dict(status="observed",frame_interval=[12,13])))))
    states={str(i):dict(ball_relation="separated" if i<2 else "apparent_contact",
            body_position="upright" if i<=12 else "bent",arm_position="front") for i in frames}
    return c,checked,states,pts


def test_reference_never_supplies_a_missing_target_receipt():
    c,checked,s,pts=example()
    checked["roles"]["reference"]=copy.deepcopy(checked["roles"]["target"])
    checked["roles"]["target"]["events"]["receive"]=dict(status="uncertain",frame_interval=None)
    note=receiving_evidence(c,checked,s,pts)
    assert note["state"]=="receipt_unresolved_upright_span" and note["receipt"] is None
    assert note["upright_overlap"]["sample_span_s"]==pytest.approx(1)
    assert note["corrective_action"] is None


def test_only_correlated_samples_in_the_bounded_interval_count():
    c,checked,s,pts=example()
    note=receiving_evidence(c,checked,s,pts)
    assert note["state"]=="supported_upright_span"
    assert note["marker_difference_s"]==pytest.approx([1.,1.2])
    assert note["upright_overlap"]["clip_frames"]==list(range(2,13))
    assert note["receipt"]["source_time_interval_s"]==pytest.approx([100.1,100.2])


def test_a_bent_sample_interrupts_the_subspan_without_erasing_a_later_upright_run():
    c,checked,s,pts=example()
    s["6"]["body_position"]="bent"
    note=receiving_evidence(c,checked,s,pts)
    assert note["state"]=="supported_upright_span"
    assert note["upright_overlap"]["clip_frames"]==list(range(7,13))
    assert note["intervening_bent_clip_frames"]==[6] and not note["continuous_hold_verified"]


def test_losing_the_ball_breaks_attribution_to_the_same_return():
    c,checked,s,pts=example()
    s["6"]["ball_relation"]="separated"
    note=receiving_evidence(c,checked,s,pts)
    assert note["state"]=="two_markers_only"
    assert note["upright_overlap"]["clip_frames"]==list(range(7,13))
    assert note["intervening_separated_clip_frames"]==[6]


def test_missing_samples_cannot_silently_fill_a_hold():
    c,checked,s,pts=example()
    for i in range(2,13):
        if i not in (2,3,7,8,12):
            s[str(i)]["ball_relation"]="unclear"
    note=receiving_evidence(c,checked,s,pts)
    assert note["state"]=="two_markers_only" and note["upright_overlap"] is None
    del s["5"]
    with pytest.raises(ValueError,match="frame-state"):receiving_evidence(c,checked,s,pts)


def test_long_inter_sample_gap_cannot_confirm_a_hold():
    c,checked,s,pts=example()
    c["media"]["target_cells"]={"T1":1,"T2":2,"T3":8,"T4":12,"T5":13,"T6":16}
    assert receiving_evidence(c,checked,s,pts)["upright_overlap"] is None


@pytest.mark.parametrize(("frames","status"),[([2,3],"order_unresolved"),([14,15],"bent_before_overlap")])
def test_touching_or_reversed_event_brackets(frames,status):
    c,checked,s,pts=example()
    checked["roles"]["target"]["events"]["receive"]["frame_interval"]=frames
    if status=="order_unresolved":
        checked["roles"]["target"]["events"]["descent"]["frame_interval"]=[3,4]
    assert receiving_evidence(c,checked,s,pts)["state"]==status


def test_wrong_athlete_and_rejected_case_are_withheld():
    c,checked,s,pts=example()
    checked["roles"]["target"]["view_status"]="wrong_person"
    assert receiving_evidence(c,checked,s,pts)["state"]=="detection_error"
    out=receiving_evidence(c,dict(accepted=False),{},pts)
    assert out["state"]=="unresolved" and out["receipt"] is None


def test_event_after_selected_squat_cannot_become_a_receipt():
    c,checked,s,pts=example()
    checked["roles"]["target"]["events"]["receive"]["frame_interval"]=[17,18]
    assert receiving_evidence(c,checked,s,pts)["receipt"] is None


def test_replay_uses_original_source_clock_and_quoted_media_path(tmp_path):
    c,checked,s,pts=example()
    note=dict(receiving_evidence(c,checked,s,pts),density="dense")
    out=tmp_path/"report.html"
    source=tmp_path/"source video.mp4"
    render(out,[note],source)
    page=out.read_text(encoding="utf8")
    assert "source%20video.mp4#t=100.0000," in page and "largest unseen gap" in page
