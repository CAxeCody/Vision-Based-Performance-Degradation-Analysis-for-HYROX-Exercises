"""Behavior tests: cycles, boundaries, occlusion, feature geometry, cache-only CLI."""
from pathlib import Path
import builtins
import csv
import numpy as np
import pytest
from hyrox.pose import PoseData, load_pose_cache
from hyrox.features import frame_features, summarize_repetitions
from hyrox.exports import clean, write_csv
from hyrox.schemas import validate_rows
from hyrox.signals import interpolate_short_gaps
from hyrox.exercises.wall_ball import (WallBallConfig, detect_bottoms, segment_signal,
    extract_frame_features, summarize_features, export_extras, validate_extras)


def cycle_signal():
    return np.interp(np.arange(211), [0,20,40,60,80,100,120,140,160,180,200,220],
                      [180,180,50,180,180,50,180,180,50,180,180,50])


def pose_and_frames(signal=None):
    signal = cycle_signal() if signal is None else signal
    landmarks = np.tile(np.full((33, 4), np.nan), (len(signal), 1, 1))
    for i in range(len(signal)):
        for joint, point in {11:(.3,.1),15:(.3,0),23:(.5,.4),25:(.4,.6),27:(.6,.9)}.items():
            landmarks[i,joint] = [*point, 0, 1]
    pose = PoseData(landmarks, np.ones(len(signal), dtype=bool),
                    dict(width=200,height=100,fps=30.,decoded_frames=len(signal)),Path("synthetic"))
    frames = frame_features(pose,"wall_ball","test-run","test-video")
    for row, angle in zip(frames, signal):
        for key in ("left_knee_deg","knee_raw_deg","knee_filled_deg","knee_smoothed_deg"):
            row[key] = float(angle)
    return pose, frames


def test_three_cycles_have_ordered_half_open_boundaries():
    result = segment_signal(cycle_signal(),30)
    assert [b["bottom_frame"] for b in result["bottoms"]] == [40,100,160]
    boundaries = result["boundaries"]
    assert [(b["start_frame"],b["end_frame"]) for b in boundaries] == [(20,80),(80,140),(140,200)]
    for before, after in zip(boundaries,boundaries[1:]):
        assert before["end_frame"] == after["start_frame"]
    assert all(b["start_frame"] < b["bottom_frame"] < b["extension_frame"] < b["end_frame"] for b in boundaries)


def test_no_zero_filling_or_false_bottom_at_unknown_gap():
    signal = cycle_signal()
    signal[34:47] = np.nan
    result = segment_signal(signal,30)
    assert all(not 34 <= b["bottom_frame"] < 47 for b in result["bottoms"])
    assert all(not (b["start_frame"] < 34 and b["end_frame"] > 47) for b in result["boundaries"])


def test_occlusion_between_bottom_and_next_onset_rejects_cycle():
    signal = cycle_signal()
    signal[64:70] = np.nan
    result = segment_signal(signal,30)
    assert any("unfilled pose gap" in r["reason"] for r in result["exclusions"])
    assert all(not (b["start_frame"] < 64 and b["end_frame"] > 70) for b in result["boundaries"])


def test_partial_start_and_end_not_counted_as_complete():
    result = segment_signal(cycle_signal()[35:185],30)
    assert len(result["bottoms"]) == 3
    assert len(result["boundaries"]) == 1
    assert len(result["exclusions"]) == 2


@pytest.mark.parametrize("signal", [np.full(60,np.nan),np.full(60,175.),np.array([]),np.array([180.,50.,180.])])
def test_empty_short_missing_or_flat_signal_is_safe(signal):
    result = segment_signal(signal,30)
    assert result["boundaries"] == []


def test_short_filled_bottom_retains_observation_and_event_flags():
    signal = cycle_signal()
    signal[40] = np.nan
    filled, flags = interpolate_short_gaps(signal,2)
    pose, frames = pose_and_frames(signal)
    for i,row in enumerate(frames):
        row.update(knee_filled_deg=float(filled[i]),knee_smoothed_deg=float(filled[i]),knee_interpolated=int(flags[i]))
    result = segment_signal(filled,30)
    extras = extract_frame_features(pose,frames)
    summaries = summarize_features(frames,extras,result["boundaries"],30)
    common = summarize_repetitions(frames,result["boundaries"],30,"synthetic")
    assert np.isnan(frames[40]["knee_raw_deg"])
    assert frames[40]["knee_interpolated"] == 1
    assert summaries[0]["events_interpolated"] == 1
    assert summaries[0]["feature_reliability"] == "REVIEW_INTERPOLATED_EVENTS"
    assert common[0]["knee_valid_fraction"] < 1
    assert common[0]["knee_interpolated_fraction"] > 0


def test_torso_uses_pixel_geometry_and_visibility():
    pose,frames = pose_and_frames()
    extras = extract_frame_features(pose,frames)
    # Shoulder-hip vector = (-40,-30) pixels, not (-.2,-.3).
    assert extras[0]["left_torso_lean_deg"] == pytest.approx(np.degrees(np.arctan2(40,30)))
    assert extras[0]["left_depth_torso"] == pytest.approx(-20/50)
    assert extras[0]["left_wrist_height_torso"] == pytest.approx(10/50)
    pose.landmarks[0,11,3] = .2
    extras = extract_frame_features(pose,frames)
    assert np.isnan(extras[0]["left_torso_lean_deg"])
    assert extras[0]["left_shoulder_visibility"] == .2


def test_wrist_reliability_is_independent_of_knee_hip():
    pose,frames = pose_and_frames()
    pose.landmarks[20:80,15,3] = .1
    extras = extract_frame_features(pose,frames)
    boundaries = segment_signal(cycle_signal(),30)["boundaries"]
    summaries = summarize_features(frames,extras,boundaries,30)
    assert summaries[0]["knee_hip_valid_fraction"] == 1
    assert summaries[0]["wrist_valid_fraction"] == 0
    assert np.isnan(summaries[0]["wrist_height_range_torso"])
    assert summaries[0]["feature_reliability"] == "LOW_VISIBILITY"


def test_all_common_and_supplement_tables_validate_and_join(tmp_path):
    pose,frames = pose_and_frames()
    boundaries = segment_signal(cycle_signal(),30)["boundaries"]
    reps = summarize_repetitions(frames,boundaries,30,"synthetic")
    extras = extract_frame_features(pose,frames)
    extra_reps = summarize_features(frames,extras,boundaries,30)
    write_csv(tmp_path/"frames.csv",frames,"frames")
    write_csv(tmp_path/"reps.csv",reps,"repetitions")
    export_extras(tmp_path,frames,extras,reps,extra_reps)
    for filename,kind in (("frames.csv","frames"),("reps.csv","repetitions")):
        with (tmp_path/filename).open(newline="",encoding="utf-8") as stream:
            validate_rows(list(csv.DictReader(stream)),kind)
    extras[0]["video_id"] = "wrong-video"
    with pytest.raises(ValueError, match="join mismatch"):
        export_extras(tmp_path,frames,extras,reps,extra_reps)


def test_feature_supplement_rejects_invalid_visibility_and_coverage():
    pose,frames = pose_and_frames()
    extras = extract_frame_features(pose,frames)
    cleaned = [{k:clean(v) for k,v in row.items()} for row in extras]
    cleaned[0]["left_knee_visibility"] = 1.2
    with pytest.raises(ValueError):
        validate_extras(cleaned,"frames")
    result = segment_signal(cycle_signal(),30)
    summaries = summarize_features(frames,extras,result["boundaries"],30)
    summaries[0]["wrist_valid_fraction"] = -1
    with pytest.raises(ValueError):
        validate_extras(summaries,"repetitions")


def test_invalid_parameters_and_fps():
    with pytest.raises(ValueError):
        WallBallConfig(prominence_deg=-1)
    with pytest.raises(ValueError):
        WallBallConfig(min_visibility=2)
    with pytest.raises(ValueError):
        detect_bottoms(cycle_signal(),0)


def test_real_cached_wall_ball_regression_without_inference(monkeypatch,tmp_path):
    root = Path(__file__).resolve().parents[1]
    candidates = list((root/"outputs/pose_cache").glob("pose-*.npz"))
    if not candidates:
        pytest.skip("Optional local cache integration fixture unavailable")
    pose = next((load_pose_cache(p) for p in candidates if load_pose_cache(p).metadata["source_name"] == "wall_ball1.mp4"),None)
    if pose is None:
        pytest.skip("Wall Ball cache unavailable")
    original_import = builtins.__import__
    def guarded(name,*args,**kwargs):
        if name in {"cv2","mediapipe"}:
            raise AssertionError("Analysis must not rerun MediaPipe or decode video")
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,"__import__",guarded)
    frames = frame_features(pose,"wall_ball","test","video")
    result = segment_signal([r["knee_smoothed_deg"] for r in frames],pose.metadata["fps"])
    assert [b["bottom_frame"] for b in result["bottoms"]] == [55,110,164]
    assert [(b["start_frame"],b["end_frame"]) for b in result["boundaries"]] == [(34,90),(90,145),(145,198)]
    extras = extract_frame_features(pose,frames)
    reps = summarize_repetitions(frames,result["boundaries"],pose.metadata["fps"],"test")
    summaries = summarize_features(frames,extras,result["boundaries"],pose.metadata["fps"])
    assert [r["feature_reliability"] for r in summaries] == ["OK"]*3
    write_csv(tmp_path/"frames.csv",frames,"frames")
    write_csv(tmp_path/"reps.csv",reps,"repetitions")
    export_extras(tmp_path,frames,extras,reps,summaries)


def test_real_legacy_replay_isolates_coordinate_change():
    from hyrox.wall_ball_validation import legacy_smooth, read_csv
    root = Path(__file__).resolve().parents[1]
    candidates = list((root/"outputs/pose_cache").glob("pose-*.npz"))
    if not candidates:
        pytest.skip("Optional local cache integration fixture unavailable")
    poses = [load_pose_cache(p) for p in candidates]
    pose = next((p for p in poses if p.metadata["source_name"] == "wall_ball1.mp4"),None)
    if pose is None:
        pytest.skip("Wall Ball cache unavailable")
    normalized_pose = PoseData(pose.landmarks,pose.detected,dict(pose.metadata,width=1,height=1),pose.cache_path)
    normalized = frame_features(normalized_pose,"wall_ball","replay","video")
    legacy = legacy_smooth([r["knee_raw_deg"] for r in normalized],pose.metadata["fps"],.33)
    archive = read_csv(root/"results/knee_angles.csv")
    np.testing.assert_allclose(legacy,[float(r["smoothed_deg"]) for r in archive],atol=1e-10,rtol=0)
    result = segment_signal(legacy,pose.metadata["fps"])
    assert [(b["start_frame"],b["end_frame"]) for b in result["boundaries"]] == [(35,91),(91,146),(146,199)]
