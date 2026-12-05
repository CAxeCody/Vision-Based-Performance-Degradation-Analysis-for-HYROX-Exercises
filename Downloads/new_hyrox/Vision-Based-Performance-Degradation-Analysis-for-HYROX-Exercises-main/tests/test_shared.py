import csv
import math
from pathlib import Path
import numpy as np
import pytest
from hyrox.geometry import angle_deg, landmark_angle, pixel_point
from hyrox.signals import interpolate_short_gaps, smooth_finite_runs
from hyrox.schemas import VERSION, validate_rows
from hyrox.exports import write_csv
from hyrox.features import frame_features, summarize_repetitions
from hyrox.pose import PoseData, load_pose_cache, get_pose


def test_pixel_geometry_corrects_non_square_image():
    # Normalized vectors (1,1) and (1,-1) look perpendicular, but at 2:1
    # aspect ratio the true pixel vectors (2,1) and (2,-1) enclose 53.13 deg.
    landmarks = np.array([[1, 1, 0, 1], [0, 0, 0, 1], [1, -1, 0, 1]])
    assert angle_deg(*landmarks[:, :2]) == pytest.approx(90)
    assert landmark_angle(landmarks, (0, 1, 2), 200, 100) == pytest.approx(53.130102354)
    assert landmark_angle(landmarks, (0, 1, 2), 100, 100) == pytest.approx(90)


@pytest.mark.parametrize("points", [((0, 0), (0, 0), (1, 1)), (None, (0, 0), (1, 1)),
                                   ((math.nan, 0), (0, 0), (1, 1))])
def test_missing_and_degenerate_angles(points):
    assert math.isnan(angle_deg(*points))


def test_visibility_is_not_interpolated_or_discarded():
    landmark = [0.2, 0.5, -0.1, 0.2]
    assert pixel_point(landmark, 200, 100) is None
    assert landmark == [0.2, 0.5, -0.1, 0.2]


def test_gap_limits_and_no_edge_extrapolation():
    raw = np.array([np.nan, 10, np.nan, 30, np.nan, np.nan, 50, np.nan])
    filled, flags = interpolate_short_gaps(raw, 1)
    assert filled[2] == 20
    assert flags.tolist() == [False, False, True, False, False, False, False, False]
    assert np.isnan(filled[[0, 4, 5, 7]]).all()
    assert math.isnan(raw[2])
    smooth = smooth_finite_runs(filled, 30)
    assert np.isnan(smooth[[0, 4, 5, 7]]).all()


def synthetic_pose():
    landmarks = np.full((12, 33, 4), np.nan)
    for i in range(12):
        for joint, point in {11: (.4, .1), 23: (.5, .4), 25: (.3 + i * .01, .6), 27: (.5, .9)}.items():
            landmarks[i, joint] = [*point, 0, 1]
    landmarks[4] = np.nan
    detected = np.ones(12, dtype=bool)
    detected[4] = False
    return PoseData(landmarks, detected, dict(width=200, height=100, fps=30., decoded_frames=12), Path("synthetic.npz"))


def clean_frames():
    from hyrox.exports import clean
    return [{k: clean(v) for k, v in row.items()} for row in
            frame_features(synthetic_pose(), "wall_ball", "run", "video")]


def test_frame_schema_roundtrip_and_no_overwrite(tmp_path):
    rows = clean_frames()
    path = tmp_path / "frames.csv"
    write_csv(path, rows, "frames")
    with path.open(newline="", encoding="utf-8") as stream:
        reloaded = list(csv.DictReader(stream))
    validate_rows(reloaded, "frames")
    assert reloaded[4]["knee_raw_deg"] == ""
    assert reloaded[4]["knee_interpolated"] == "1"
    assert reloaded[4]["pose_detected"] == "0"
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_csv(path, rows, "frames")
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", [dict(frame_index=2), dict(timestamp_s=-1), dict(knee_raw_deg=181),
                                     dict(knee_interpolated=1), dict(schema_version="2"),
                                     dict(exercise="unknown"), dict(left_knee_deg="nan")])
def test_frame_schema_rejects_invalid_records(change):
    rows = clean_frames()
    rows[0].update(change)
    with pytest.raises(ValueError):
        validate_rows(rows, "frames")


def test_missing_column_and_mixed_identity_rejected():
    rows = clean_frames()
    del rows[0]["timestamp_s"]
    with pytest.raises(ValueError):
        validate_rows(rows, "frames")
    rows = clean_frames()
    rows[1]["video_id"] = "another-video"
    with pytest.raises(ValueError):
        validate_rows(rows, "frames")


def test_rep_schema_and_half_open_boundaries(tmp_path):
    frames = frame_features(synthetic_pose(), "sandbag_lunge", "run", "video")
    boundaries = [dict(rep_id=1, start_frame=0, end_frame=6, complete=1),
                  dict(rep_id=2, start_frame=6, end_frame=12, complete=1)]
    reps = summarize_repetitions(frames, boundaries, 30, "test")
    write_csv(tmp_path / "reps.csv", reps, "repetitions")
    assert reps[0]["knee_valid_fraction"] == pytest.approx(5 / 6)
    assert reps[0]["knee_interpolated_fraction"] == pytest.approx(1 / 6)
    assert reps[1]["end_frame"] == len(frames)
    reps[1]["start_frame"] = 5
    with pytest.raises(ValueError):
        validate_rows(reps, "repetitions")
    boundaries[1]["end_frame"] = 13
    with pytest.raises(ValueError):
        summarize_repetitions(frames, boundaries, 30, "test")


def test_rep_schema_duplicate_id_and_invalid_fraction():
    frames = frame_features(synthetic_pose(), "burpee_broad_jump", "run", "video")
    reps = summarize_repetitions(frames, [dict(rep_id=1, start_frame=0, end_frame=12)], 30, "test")
    reps[0]["knee_valid_fraction"] = 1.1
    with pytest.raises(ValueError):
        validate_rows(reps, "repetitions")


def test_cache_roundtrip_preserves_raw_missing_and_visibility(tmp_path):
    import json
    pose = synthetic_pose()
    path = tmp_path / "pose.npz"
    np.savez_compressed(path, landmarks=pose.landmarks, detected=pose.detected,
                        metadata=json.dumps(pose.metadata))
    restored = load_pose_cache(path)
    np.testing.assert_equal(restored.landmarks, pose.landmarks)
    np.testing.assert_array_equal(restored.detected, pose.detected)


def test_cached_pose_does_not_import_inference_modules(tmp_path, monkeypatch):
    import builtins
    import json
    from hashlib import sha256
    from hyrox import pose as module
    video = tmp_path / "video.mp4"
    video.write_bytes(b"cache-test-source")
    monkeypatch.setattr(module, "version", lambda package: "test-version")
    identity = dict(cache_version=1, source_sha256=module.file_hash(video),
                    mediapipe_version="test-version", opencv_version="test-version", config=module.POSE_CONFIG)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    pose = synthetic_pose()
    path = tmp_path / f"pose-{key}.npz"
    np.savez_compressed(path, landmarks=pose.landmarks, detected=pose.detected,
                        metadata=json.dumps(dict(pose.metadata, **identity)))
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name in {"cv2", "mediapipe"}:
            raise AssertionError("Cache hit must not load inference")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    assert get_pose(video, tmp_path).cache_path == path
