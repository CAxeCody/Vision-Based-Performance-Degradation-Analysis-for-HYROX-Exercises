from copy import deepcopy
from pathlib import Path

import pytest

from hyrox.aqa.coach_report import hand_review_html
from hyrox.aqa.event_explanation import reviewed_ascent
from hyrox.aqa.receiving_feedback import present_receiving
from test_event_explanation import case_and_checked
from test_coach_receiving_feedback import case_note, proposal


def conflict(frame, roles, path, side="LEFT"):
    return dict(clip_frame=frame,clip_pts_s=frame/10,original_frame=100+frame,original_pts_s=10+frame/10,
                roles=roles,image=str(path),image_sha256="a"*64,landmark_evidence=dict(low_sides=[side]))


def test_retimed_bracket_uses_clip_clock_and_cites_only_the_relevant_target_image(tmp_path):
    case,original=case_and_checked(hands=(12,13))
    _,after=case_and_checked(hands=(12,15))
    image=tmp_path/"target.jpg"
    changes=[conflict(6,["target"],tmp_path/"pre.jpg"),conflict(11,["reference"],tmp_path/"ref.jpg"),
             conflict(14,["target"],tmp_path/"next.jpg"),conflict(13,["target","reference"],image)]
    old=deepcopy(original)
    row=reviewed_ascent(case,original,after,changes)
    evidence=row["hand_review"]
    assert row["action"] is None and row["markers"]["arm_rise"]["frames"]==[12,15]
    assert evidence["original_frames"]==[12,13] and evidence["reviewed_frames"]==[12,15] and old==original
    assert evidence["reference_only_conflicts"]==1 and [v["frame"] for v in evidence["target_ascent_conflicts"]]==[14,13]
    assert evidence["target_ascent_conflicts"][1]["original_pts_s"]==11.3
    html=hand_review_html(evidence)
    assert "frame 13 at 1.30 s" in html and image.as_uri() in html and "left wrist" in html
    assert "1.200–1.300" in html and "1.200–1.500" in html and "ref.jpg" not in html


def test_conflict_can_withhold_a_crossing_but_the_remaining_body_marker_still_has_a_replay(tmp_path):
    case,original=case_and_checked()
    _,after=case_and_checked(hands=None)
    row=reviewed_ascent(case,original,after,[conflict(13,["target"],tmp_path/"flag.jpg")])
    assert row["status"]=="one_marker" and list(row["markers"])==["rise_settled"]
    assert row["hand_review"]["reviewed_frames"] is None and row["interval_s"] is None
    assert "unresolved" in hand_review_html(row["hand_review"])


@pytest.mark.parametrize("mode",["wrong_person","occluded_reference","original_rejected"])
def test_filtered_states_cannot_reauthorize_a_withheld_source_pair(mode):
    case,original=case_and_checked()
    after=deepcopy(original)
    if mode=="original_rejected":
        original=dict(accepted=False,errors=["reference: unavailable"])
    elif mode=="wrong_person":
        original["roles"]["target"]["view_status"]="wrong_person"
    else:
        original["roles"]["reference"]["view_status"]="occluded"
    row=reviewed_ascent(case,original,after,[conflict(13,["target"],Path("wrong.jpg"))])
    assert not row["markers"] and "hand_review" not in row and row["action"] is None


def test_reference_conflicts_do_not_describe_the_target_and_unknown_bottom_has_no_ascent_flags(tmp_path):
    case,original=case_and_checked()
    for changes in [[conflict(13,["reference"],tmp_path/"ref.jpg")],[conflict(13,["target"],tmp_path/"t.jpg")]]:
        if "target" in changes[0]["roles"]:
            case["plan"].pop("target_bottom_frame")
        evidence=reviewed_ascent(case,original,original,changes)["hand_review"]
        assert not evidence["target_ascent_conflicts"] and hand_review_html(evidence)==""


@pytest.mark.parametrize("receiving_only",[False,True])
def test_sparse_arm_only_suggestion_stays_a_replay_even_without_detailed_ascent(receiving_only):
    original=proposal("separate_rise_and_arm_motion")
    before=deepcopy(original)
    row,=present_receiving([dict(rep_id=3)],[original],{3:case_note()} if receiving_only else {})
    assert row["raw_selector_pattern"]=="separate_rise_and_arm_motion" and original==before
    assert row["screen"]["action"] is None and "pause unverified" in row["screen"]["next_check"]
    assert bool(row.get("receiving_evidence"))==receiving_only
