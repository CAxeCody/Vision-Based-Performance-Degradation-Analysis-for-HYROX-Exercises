import copy
import json
from types import SimpleNamespace

import pytest

from hyrox.aqa import receiving_feedback as feedback
from hyrox.pose import file_hash
import review_wall_ball_receiving as reviewer


def proposal(pattern):
    return dict(rep_id=3, status="screened", screen=dict(
        accepted=True, pattern=pattern, status="detection_error" if pattern=="detection_error" else "provisional",
        title="Selector title", action="Selector cue", next_check="Replay the rise.", target_frames=[7, 8],
        reference_frames=[1, 2]))


def case_note():
    return dict(state="bent_before_overlap", title="Bend before overlap", reason="Bend precedes overlap.",
                bend=dict(clip_frames=[7, 8]), receipt=dict(clip_frames=[10, 11]), upright_overlap=None,
                player_intervals_s=dict(bend=[.7, .8], receipt=[1., 1.1]))


@pytest.mark.parametrize("pattern", ["normal_return_wait","extra_reset_after_catch"])
def test_sparse_receiving_abstains_without_overwriting_selector(pattern):
    original=proposal(pattern)
    before=copy.deepcopy(original)
    outcome,=feedback.present_receiving([dict(rep_id=3)],[original],{})
    assert original==before
    assert outcome["raw_selector_pattern"]==pattern
    assert outcome["screen"]["pattern"]=="cannot_tell"
    assert outcome["screen"]["action"] is None and not outcome["screen"]["target_frames"]
    assert "Selector" not in outcome["screen"]["next_check"]


def test_offline_target_note_with_playback_markers_and_no_invented_reference():
    item,=feedback.present_receiving([dict(rep_id=3)],[],{3:case_note()})
    screen=item["screen"]
    assert item["status"]=="saved_frame_review" and screen["action"] is None
    assert "0.70–0.80" in screen["next_check"] and "1.00–1.10" in screen["next_check"]
    assert screen["target_frames"]==[7,8,10,11] and screen["reference_frames"]==[]
    assert feedback.present_receiving([dict(rep_id=3)],[],{})==[]


def test_identity_errors_override_timing_and_other_cues_keep_their_own_evidence():
    plans=[dict(rep_id=3)]; note=case_note()
    wrong=proposal("detection_error")
    assert feedback.present_receiving(plans,[wrong],{3:note})==[wrong]
    other=proposal("visible_trunk_change")
    got,=feedback.present_receiving(plans,[other],{3:note})
    assert got["screen"]["action"]==other["screen"]["action"]
    assert got["screen"]["reference_frames"]==[1,2] and "1.00–1.10" in got["screen"]["next_check"]
    flagged,=feedback.present_receiving(plans,[other],{3:dict(note,state="detection_error")})
    assert flagged["screen"]["status"]=="detection_error" and flagged["screen"]["action"] is None


@pytest.fixture
def saved(tmp_path,monkeypatch):
    video=tmp_path/"video";video.write_bytes(b"source")
    view=tmp_path/"view";view.write_bytes(b"review")
    sha=file_hash(video);run=dict(hashes={"frames.csv":"fixed"},frames=[dict(timestamp_s=i/10) for i in range(12)])
    (tmp_path/"prepared.json").write_text(json.dumps(dict(video=str(video),source_sha256=sha,input_sha256=run["hashes"],
        review_config_sha256=file_hash(view))))
    (tmp_path/"comparison.json").write_text(json.dumps(dict(prepared_dir=str(tmp_path))))
    plan=dict(rep_id=3,reference_rep_id=1,target_start_frame=5,target_end_frame=12,reference_start_frame=0,
              reference_end_frame=5,fps=10.)
    row=dict(case=dict(plan=plan),density="dense",checked=dict(accepted=True,roles={"reference":{"view_status":"usable"}}),states={})
    monkeypatch.setattr(reviewer,"load_comparison",lambda _:dict(rows=[row],pts=[],clock="original_source_PTS",
        sha256="original",protocol_sha256="protocol",cases_sha256="cases"))
    monkeypatch.setattr(reviewer,"receiving_evidence",lambda *args:case_note())
    return SimpleNamespace(directory=tmp_path,sha=sha,run=run,view=view,row=row,plan=plan)


def test_receiving_video_and_run_binding_and_player_clock(saved):
    b=saved
    def load(sha=b.sha,run=b.run,view=b.view,plan=None):
        return feedback.load_receiving_notes(b.directory,sha,run,view,[plan or b.plan])
    notes,proof=load()
    assert proof["attached_rep_ids"]==[3] and notes[3]["player_intervals_s"]["receipt"]==[1.,1.1]
    with pytest.raises(ValueError,match="different input video"):load(sha="other")
    with pytest.raises(ValueError,match="different segmentation"):load(run=dict(b.run,hashes={}))
    different=b.directory/"alternative";different.write_bytes(b"different reviewer")
    with pytest.raises(ValueError,match="different view"):load(view=different)
    with pytest.raises(ValueError,match="frame boundaries"):load(plan=dict(b.plan,reference_rep_id=2))
    with pytest.raises(ValueError,match="no target"):load(plan=dict(b.plan,rep_id=4))


def test_failed_reference_is_not_a_target_fault(saved,monkeypatch):
    b=saved
    b.row["checked"]=dict(accepted=False,errors=["reference: impossible order"])
    monkeypatch.setattr(reviewer,"receiving_evidence",lambda *args:dict(case_note(),state="unresolved",receipt=None,bend=None))
    notes,_=feedback.load_receiving_notes(b.directory,b.sha,b.run,b.view,[b.plan])
    assert notes[3]["state"]=="unresolved" and "reference Rep 1" in notes[3]["reason"]
    assert notes[3]["player_intervals_s"]=={}
