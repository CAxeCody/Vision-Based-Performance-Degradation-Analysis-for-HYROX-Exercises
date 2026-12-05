import numpy as np
import pytest

from hyrox.aqa.ascent_replay import ascent_replays
from hyrox.aqa.event_explanation import HAND_REVIEW, VERSION


@pytest.fixture
def clip():
    n = 140
    x = np.arange(n) % 70
    knee = 60 + 90*np.clip((x-24)/16, 0, 1)
    wrist = .1 + .7*np.clip((x-31)/10, 0, 1)
    frames = [dict(selected_side="right", pose_detected=1, right_knee_deg=v, right_hip_deg=v) for v in knee]
    visible = {"right_"+j+"_visibility": 1.0 for j in ("shoulder","hip","knee","ankle","wrist")}
    extras = [dict(visible, right_wrist_height_torso=v) for v in wrist]
    recs = [dict(rep_id=i+1, start_frame=4+70*i, bottom_frame=24+70*i, extension_frame=41+70*i,
                 end_frame=65+70*i, eligible=True, comparison_group="camera", exclusion_reason=None) for i in range(2)]
    shared = dict(manifest=dict(run_id="run",raw_pose_metadata=dict(source_sha256="source")),hashes={"frames.csv":"hash"},
                  fps=30,frames=frames,extras=extras,reps=[dict(rep_id=str(i),complete="1") for i in (1,2)],
                  rep_extras={i:{"events_interpolated":"0"} for i in (1,2)})
    assessment = dict(run_id="run",source_sha256="source",input_sha256=shared["hashes"],records=recs,view_reviewed=True)
    coach = dict(plans=[dict(rep_id=1,reference_rep_id=2,target_start_frame=4,target_end_frame=65,
                             reference_start_frame=74,reference_end_frame=135)],outcomes=[])
    return shared, assessment, coach, (5+np.arange(n)/30).tolist(), set()


def saved(clip, status="one_marker", frames=(37,40)):
    shared, assessment, coach, pts, errors = clip
    marker = dict(frames=list(frames),time_s=[pts[i] for i in frames])
    ascent = dict(version=VERSION,status=status,hand_review=dict(policy=HAND_REVIEW),markers={"arm_rise":marker})
    coach["outcomes"] = [dict(rep_id=1,ascent_evidence=ascent)]
    return ascent


def test_pose_replay_uses_source_time_and_labels_measured_lift(clip):
    row, = ascent_replays(*clip)
    marker = row["markers"]["wrist_20"]
    assert row["source"]=="observed_pose" and row["reason"] is None
    assert marker["time_s"] == [clip[3][i] for i in marker["frames"]]
    assert 5.8 <= row["replay_s"][0] <= marker["time_s"][0] <= marker["time_s"][1] <= row["replay_s"][1]
    assert "right wrist" in row["suggestion"] and "knees" in row["suggestion"]
    assert "catch" not in row["suggestion"]


def test_readable_arm_only_is_displayed_without_a_ball_judgment(clip):
    saved(clip)
    row, = ascent_replays(*clip)
    assert row["source"]=="reviewed_images" and list(row["markers"])==["arm_rise"]
    assert "height of your hands" in row["suggestion"]
    assert "reviewed frames show" not in row["suggestion"].lower()
    assert all(w not in row["suggestion"] for w in ("ball","release","upright"))


@pytest.mark.parametrize(("change","expected"),[
    ("unknown_review","view_unreviewed"), ("bad_ref","detection_error"), ("clock","decoded_clock_unavailable"),
    ("group","pair_outside_eligible_view"), ("missing_wrist","missing_observations_in_short_phase"),
    ("interp","bottom_or_extension_lacks_raw_support"), ("jitter","irregular_rep_clock"),
    ("rejected","reviewed_ascent_unresolved"), ("wrong_times","review_clock_mismatch"),
    ("end","review_frames_outside_target_ascent")])
def test_withheld_cases_remain_in_denominator(clip,change,expected):
    shared, assessment, coach, pts, errors = clip
    if change=="unknown_review": assessment["view_reviewed"]=False
    if change=="bad_ref": errors.add(2)
    if change=="clock": pts[40]=pts[39]
    if change=="group": assessment["records"][1]["comparison_group"]="cut"
    if change=="missing_wrist": shared["extras"][31]["right_wrist_visibility"]=.1
    if change=="interp": shared["rep_extras"][1]["events_interpolated"]="1"
    if change=="jitter": pts[30]+=.01
    if change=="rejected": saved(clip,"unverified")
    if change=="wrong_times": saved(clip)["markers"]["arm_rise"]["time_s"][0]-=.15
    if change=="end": saved(clip,frames=(62,65))
    row,=ascent_replays(*clip)
    assert row["reason"]==expected and row["suggestion"] is None and row["replay_s"] is None


def test_wrong_run_and_shifted_selection_rejected(clip):
    clip[2]["plans"][0]["target_start_frame"]+=1
    with pytest.raises(ValueError, match="boundaries"):
        ascent_replays(*clip)
    clip[1]["source_sha256"]="different"
    with pytest.raises(ValueError, match="different runs"):
        ascent_replays(*clip)


def test_saved_frames_seek_in_the_annotated_player_clock(clip):
    saved(clip)
    player = np.arange(140)/30
    row, = ascent_replays(*clip, player_times=player)
    marker = row["markers"]["arm_rise"]
    assert marker["time_s"] == [clip[3][37],clip[3][40]]
    assert marker["player_time_s"] == [player[37],player[40]]
    assert row["replay_s"][1] < 2 and "0.88–1.68" in row["suggestion"]
    assert "1.23–1.33" not in row["suggestion"]
    row, = ascent_replays(*clip, player_times=player[:-1])
    assert row["reason"] == "player_clock_unavailable" and row["suggestion"] is None
