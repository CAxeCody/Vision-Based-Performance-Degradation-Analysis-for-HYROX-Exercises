"""Phase 3A tests use synthetic/constructed arrays, never downloaded datasets."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from hyrox.refinement.data import (PoseSequence, JOINTS, save_sequence, load_sequence,
                                   validate_splits, model_input)
from hyrox.refinement.adapters import (from_named_xy, from_fit3d_projected,
    project_world_to_pixels, from_penn_action_labels, from_mediapipe)
from hyrox.refinement.masking import make_plan, apply_mask, MaskPlan
from hyrox.refinement.baselines import recover, derived_pose
from hyrox.refinement.evaluation import evaluate, aggregate, evaluate_events
from hyrox.refinement.experiment import synthetic_sequence, run_experiment, load_pairs
from hyrox.pose import PoseData


def sequence():
    return synthetic_sequence(0,0)


def test_roundtrip_preserves_names_masks_provenance_and_missing_values(tmp_path):
    source=sequence()
    masked,_=apply_mask(source,make_plan(source,5,"leg",start=30))
    path=tmp_path/"pose.npz"
    save_sequence(path,masked)
    loaded=load_sequence(path)
    np.testing.assert_equal(loaded.xy,masked.xy)
    np.testing.assert_equal(loaded.visibility,source.visibility)
    np.testing.assert_array_equal(loaded.observed,masked.observed)
    assert loaded.metadata["source_type"]=="synthetic_annotation"
    assert loaded.metadata["is_synthetic"] is True
    assert loaded.metadata["joint_names"]==list(JOINTS)
    with pytest.raises(FileExistsError):
        save_sequence(path,source)


@pytest.mark.parametrize("change", [dict(athlete_id="unknown"),dict(source_type="truth_maybe"),
    dict(is_synthetic=False),dict(width=0),dict(coordinate_space="normalized")])
def test_sequence_rejects_ambiguous_or_invalid_metadata(change):
    source=sequence()
    with pytest.raises(ValueError):
        PoseSequence(source.xy,source.visibility,source.observed,source.timestamps,
                     dict(source.metadata,**change))


def test_arrays_are_copied_and_readonly():
    source=sequence()
    with pytest.raises(ValueError):
        source.xy[0,0]=0
    with pytest.raises(TypeError):
        source.metadata["athlete_id"]="changed"


def test_irregular_timebase_and_wrong_joint_order_are_rejected():
    source=sequence()
    times=source.timestamps.copy()
    times[20:]+=.01
    with pytest.raises(ValueError,match="CFR"):
        PoseSequence(source.xy,source.visibility,source.observed,times,source.metadata)
    with pytest.raises(ValueError,match="joint order"):
        PoseSequence(source.xy,source.visibility,source.observed,source.timestamps,
                     dict(source.metadata,joint_names=list(JOINTS)[::-1]))


@pytest.mark.parametrize("pattern,njoints",[("knee",1),("hip",1),("ankle",1),("leg",3)])
@pytest.mark.parametrize("length",[5,10,20])
@pytest.mark.parametrize("side",["left","right"])
def test_masks_exact_pattern_length_and_side_without_modifying_source(pattern,njoints,length,side):
    source=sequence()
    before=source.xy.copy()
    plan=make_plan(source,length,pattern,side,seed=13,start=40)
    corrupted,mask=apply_mask(source,plan)
    assert mask.sum()==length*njoints
    assert np.isnan(corrupted.xy[mask]).all()
    assert not corrupted.observed[mask].any()
    np.testing.assert_array_equal(corrupted.visibility,source.visibility)
    np.testing.assert_array_equal(corrupted.xy[~mask],source.xy[~mask])
    np.testing.assert_array_equal(source.xy,before)
    unaffected=mask[:,:4] if side=="right" else mask[:,4:]
    assert not unaffected.any()


def test_random_seed_and_saved_fixed_plan_are_reproducible():
    source=sequence()
    first=make_plan(source,10,"leg",seed=17)
    assert first==make_plan(source,10,"leg",seed=17)
    restored=MaskPlan.from_dict(json.loads(json.dumps(first.to_dict())))
    assert restored==first
    assert len({make_plan(source,5,"knee",seed=s).start for s in range(10)})>1
    other=synthetic_sequence(1,0)
    with pytest.raises(ValueError):
        apply_mask(other,first)


@pytest.mark.parametrize("length",[5,10,20])
def test_linear_fills_all_internal_lengths_and_bounded_retains_gaps(length):
    source=sequence()
    corrupted,hidden=apply_mask(source,make_plan(source,length,"leg",start=50))
    raw,linear,bounded=(recover(corrupted,m) for m in ("raw","linear","bounded"))
    assert not raw.available[hidden].any()
    assert linear.available[hidden].all()
    assert linear.imputed[hidden].all()
    assert not bounded.available[hidden].any()  # floor(.15*30)=4, less than every gap
    assert np.isnan(linear.prediction_confidence).all()
    assert not linear.corrected.any()
    np.testing.assert_equal(linear.xy[~hidden],corrupted.xy[~hidden])


def test_bounded_reuses_shared_small_gap_behavior():
    source=sequence()
    corrupted,mask=apply_mask(source,make_plan(source,3,"knee",start=40))
    result=recover(corrupted,"bounded")
    assert result.available[mask].all()


@pytest.mark.parametrize("start",[0,235])
def test_edge_gaps_never_extrapolate(start):
    source=sequence()
    with pytest.raises(ValueError):
        make_plan(source,5,"knee",start=start)
    corrupted,mask=apply_mask(source,make_plan(source,5,"knee",start=start,interior=False))
    for method in ("linear","bounded"):
        result=recover(corrupted,method)
        assert not result.available[mask].any()


def test_invalid_or_entire_sequence_gaps_and_plan_boundaries():
    source=sequence()
    for length in (0,-1,241):
        with pytest.raises(ValueError):
            make_plan(source,length,"knee")
    plan=make_plan(source,240,"leg",start=0,interior=False)
    corrupted,mask=apply_mask(source,plan)
    assert not recover(corrupted,"linear").available[mask].any()
    with pytest.raises(ValueError):
        apply_mask(source,replace(plan,stop=999))


def test_hidden_values_cannot_leak_to_baselines_or_model_input():
    source=sequence()
    plan=make_plan(source,20,"leg",start=80)
    corrupted,hidden=apply_mask(source,plan)
    changed=source.xy.copy()
    changed[hidden]+=10000
    alternative=PoseSequence(changed,source.visibility,source.observed,source.timestamps,source.metadata)
    alternative,_=apply_mask(alternative,plan)
    for method in ("raw","linear","bounded"):
        np.testing.assert_equal(recover(corrupted,method).xy,recover(alternative,method).xy)
    np.testing.assert_array_equal(model_input(corrupted),model_input(alternative))
    inputs=model_input(corrupted)
    assert np.isfinite(inputs).all() and inputs.shape==(240,8,5)
    assert (inputs[hidden]==0).all()
    assert np.isnan(corrupted.xy[hidden]).all()


def test_constant_velocity_interpolation_is_exact_with_no_smoothing():
    source=sequence()
    xy=np.zeros_like(source.xy)
    xy[...,0]=np.arange(240)[:,None]*2+np.arange(8)
    xy[...,1]=np.arange(240)[:,None]*3+np.arange(8)*2
    source=PoseSequence(xy,source.visibility,source.observed,source.timestamps,source.metadata)
    corrupted,hidden=apply_mask(source,make_plan(source,20,"leg",start=80))
    result=recover(corrupted,"linear")
    np.testing.assert_allclose(result.xy,source.xy,atol=1e-12)
    row=evaluate(result,source,hidden)
    assert row["joint_position_error_px"]==pytest.approx(0,abs=1e-12)
    assert row["joint_recovery_coverage"]==1


def test_evaluation_has_explicit_coverage_and_no_fake_zero_error():
    source=sequence()
    corrupted,hidden=apply_mask(source,make_plan(source,10,"knee",start=70))
    raw=evaluate(recover(corrupted,"raw"),source,hidden)
    assert raw["joint_eligible"]==10 and raw["joint_recovered"]==0
    assert raw["joint_position_error_px"] is None
    assert raw["left_knee_mae_deg"] is None
    assert raw["left_hip_eligible"]==10
    assert raw["right_knee_eligible"]==0
    linear=evaluate(recover(corrupted,"linear"),source,hidden)
    assert linear["joint_position_error_px"]>0
    assert linear["left_knee_mae_deg"]>=0
    summary=aggregate([raw,linear])
    assert summary["joint_coverage"]==.5
    assert summary["joint_position_error_px"]==linear["joint_position_error_px"]
    with pytest.raises(ValueError,match="not concealed"):
        evaluate(recover(source,"raw"),source,hidden)


def test_estimated_pose_is_not_a_ground_truth_target():
    source=sequence()
    corrupted,hidden=apply_mask(source,make_plan(source,5,"knee",start=30))
    target=PoseSequence(source.xy,source.visibility,source.observed,source.timestamps,
                        dict(source.metadata,source_type="synthetic_prediction"))
    with pytest.raises(ValueError,match="ground-truth"):
        evaluate(recover(corrupted,"linear"),target,hidden)
    assert evaluate_events(None)["status"]=="not_evaluated"
    with pytest.raises(NotImplementedError):
        evaluate_events({}, {})


def test_missing_reference_points_do_not_create_scores(tmp_path):
    source=sequence()
    reference=PoseSequence(source.xy,source.visibility,np.zeros_like(source.observed),
                            source.timestamps,source.metadata)
    plan=make_plan(reference,5,"knee",start=30)
    rows=run_experiment(tmp_path,[(source,reference,"test")],fixed_plans=[plan])
    assert all(row["joint_eligible"]==0 and row["joint_position_error_px"] is None for row in rows)
    assert "N/A" in (tmp_path/"REPORT.md").read_text()


def test_source_missingness_and_prediction_confidence_are_independent():
    source=sequence()
    corrupted,hidden=apply_mask(source,make_plan(source,5,"knee",start=30))
    filled=recover(corrupted,"linear")
    confidence=np.full(source.observed.shape,np.nan)
    confidence[hidden]=.25
    future_model_result=derived_pose(corrupted,filled.xy,"test_contract_only","model",confidence)
    assert future_model_result.imputed[hidden].all()
    assert np.all(future_model_result.prediction_confidence[hidden]==.25)
    assert not future_model_result.source.observed[hidden].any()
    np.testing.assert_equal(future_model_result.source.visibility,source.visibility)
    with pytest.raises(ValueError,match="layout"):
        derived_pose(corrupted,filled.xy[:3],"bad","model")


def test_projected_fit3d_adapter_and_camera_convention():
    K=np.array([[100.,0,320],[0,100,240],[0,0,1]])
    points=np.tile(np.array([1.,2.,10.]),(4,8,1))
    points[0,0,2]=-1
    xy,valid=project_world_to_pixels(points,K,np.eye(3),np.zeros(3))
    np.testing.assert_allclose(xy[1,0],[330,260])
    assert not valid[0,0] and np.isnan(xy[0,0]).all()
    base=sequence()
    meta=dict(base.metadata,dataset="Fit3D",is_synthetic=False,source_type="ground_truth")
    seq=from_fit3d_projected(xy,JOINTS,meta,valid=valid)
    assert seq.xy.shape==(4,8,2)
    assert np.isnan(seq.visibility).all()  # camera projection does not establish visibility
    assert not seq.observed[0,0]


def test_camera_translation_distortion_and_invalid_camera():
    K=np.array([[100.,0,320],[0,100,240],[0,0,1]])
    points=np.tile(np.array([0.,0.,10.]),(3,8,1))
    direct,_=project_world_to_pixels(points,K,np.eye(3),np.array([1.,2.,0.]))
    distorted,_=project_world_to_pixels(points,K,np.eye(3),np.array([1.,2.,0.]),distortion=np.zeros(5))
    np.testing.assert_allclose(direct,distorted)
    np.testing.assert_allclose(direct[0,0],[330,260])
    with pytest.raises(ValueError):
        project_world_to_pixels(points,K,np.zeros((3,3)),np.zeros(3))


def test_single_missing_endpoint_does_not_enable_extrapolation():
    source=sequence()
    observed=source.observed.copy()
    observed[:40,2]=False
    native_missing=PoseSequence(source.xy,source.visibility,observed,source.timestamps,source.metadata)
    corrupted,mask=apply_mask(native_missing,make_plan(native_missing,5,"knee",start=40))
    result=recover(corrupted,"linear")
    assert not result.available[mask].any()


def test_named_joint_reordering_and_penn_action_visibility():
    base=sequence()
    reversed_sequence=from_named_xy(base.xy[:,::-1],list(JOINTS)[::-1],base.metadata)
    np.testing.assert_equal(reversed_sequence.xy,base.xy)
    meta=dict(base.metadata,dataset="PennAction",is_synthetic=False,source_type="ground_truth")
    labels=dict(x=np.tile(np.arange(13),(4,1)),y=np.tile(np.arange(13)*2,(4,1)),visibility=np.ones((4,13)))
    labels["visibility"][0,9]=0
    seq=from_penn_action_labels(labels,meta)
    assert not seq.observed[0,2]
    assert seq.xy[0,2,0]==9  # low-visibility source annotation is retained, not zero-filled
    assert np.isnan(recover(seq,"raw").xy[0,2]).all()


def test_mediapipe_source_adapter_preserves_cache_arrays():
    source=sequence()
    landmarks=np.zeros((240,33,4))
    landmarks[...,:2]=.5
    landmarks[...,3]=1
    landmarks[0,25,3]=.1
    before=landmarks.copy()
    pose=PoseData(landmarks,np.ones(240,dtype=bool),dict(width=640,height=480,fps=30),Path('not-written'))
    meta=dict(source.metadata,is_synthetic=False,source_type="mediapipe_prediction",dataset="local_video")
    seq=from_mediapipe(pose,meta)
    assert not seq.observed[0,2] and seq.visibility[0,2]==.1
    np.testing.assert_equal(pose.landmarks,before)


def test_subject_and_original_recording_leakage_rejected():
    source=sequence()
    other_view=synthetic_sequence(0,1)
    with pytest.raises(ValueError,match="leakage"):
        validate_splits([(source,"train"),(other_view,"test")])
    disguised=PoseSequence(source.xy,source.visibility,source.observed,source.timestamps,
                           dict(source.metadata,athlete_id="different",video_id="different"))
    with pytest.raises(ValueError,match="leakage"):
        validate_splits([(source,"train"),(disguised,"val")])


def test_fixed_plan_experiment_is_deterministic_and_exports_no_event_scores(tmp_path):
    source=sequence()
    plan=make_plan(source,10,"leg",seed=7,start=80)
    first,second=tmp_path/"first",tmp_path/"second"
    first.mkdir(); second.mkdir()
    pairs=[(source,source,"test")]
    rows=run_experiment(first,pairs,seed=7,fixed_plans=[plan])
    replay=run_experiment(second,pairs,seed=99,fixed_plans=[plan])
    assert rows==replay
    assert len(rows)==3
    assert json.loads((first/"event_evaluation.json").read_text())["status"]=="not_evaluated"
    assert "N/A" in (first/"REPORT.md").read_text()
    with pytest.raises(FileExistsError):
        run_experiment(first,pairs,fixed_plans=[plan])


def test_local_manifest_loads_without_any_download_and_rejects_leakage(tmp_path):
    first,second=sequence(),synthetic_sequence(0,1)
    save_sequence(tmp_path/"first.npz",first)
    save_sequence(tmp_path/"second.npz",second)
    manifest=dict(schema_version="pose8_pairs.v1",pairs=[
        dict(input="first.npz",target="first.npz",split="train"),
        dict(input="second.npz",target="second.npz",split="test")])
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="leakage"):
        load_pairs(path)
    manifest["pairs"][0]["split"]="test"
    path.write_text(json.dumps(manifest))
    assert len(load_pairs(path))==2
