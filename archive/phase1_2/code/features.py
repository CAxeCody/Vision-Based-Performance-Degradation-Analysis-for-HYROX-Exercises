"""Common bilateral joint features; no exercise-specific segmentation assumptions."""
import math
import numpy as np
from .geometry import landmark_angle, angle_deg, pixel_point
from .schemas import VERSION, EXERCISES
from .signals import interpolate_short_gaps, smooth_finite_runs

# Stable MediaPipe Pose landmark indices (also recorded by name in the cache).
JOINTS = {"left_knee": (23, 25, 27), "right_knee": (24, 26, 28),
          "left_hip": (11, 23, 25), "right_hip": (12, 24, 26)}


def frame_features(pose, exercise, run_id, video_id, min_visibility=0.5,
                   max_gap_s=0.15, smooth_s=0.33):
    if exercise not in EXERCISES:
        raise ValueError("Unknown exercise")
    if not math.isfinite(min_visibility) or not 0 <= min_visibility <= 1:
        raise ValueError("Visibility must be within [0,1]")
    if not math.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("Gap duration must be nonnegative and finite")
    meta = pose.metadata
    identity = dict(schema_version=VERSION, exercise=exercise, run_id=run_id, video_id=video_id)
    rows = []
    for frame, landmarks in enumerate(pose.landmarks):
        row = dict(identity, frame_index=frame, timestamp_s=frame / meta["fps"],
                   pose_detected=int(pose.detected[frame]))
        for name, indices in JOINTS.items():
            row[name + "_deg"] = landmark_angle(landmarks, indices, meta["width"], meta["height"], min_visibility)
        rows.append(row)
    side = max(("left", "right"), key=lambda s: sum(np.isfinite(r[s + "_knee_deg"]) for r in rows))
    raw = np.array([r[side + "_knee_deg"] for r in rows])
    filled, flags = interpolate_short_gaps(raw, int(max_gap_s * meta["fps"]))
    smoothed = smooth_finite_runs(filled, meta["fps"], smooth_s)
    # Savitzky-Golay can slightly overshoot; angles have physical bounds.
    smoothed = np.clip(smoothed, 0, 180)
    for i, row in enumerate(rows):
        row.update(selected_side=side, knee_raw_deg=float(raw[i]), knee_filled_deg=float(filled[i]),
                   knee_smoothed_deg=float(smoothed[i]), knee_interpolated=int(flags[i]))
    return rows


def summarize_repetitions(frames, boundaries, fps, boundary_source):
    """boundaries: dictionaries with rep_id,start_frame,end_frame,complete (0/1)."""
    if not frames or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Frames and positive FPS required")
    output = []
    for rep in boundaries:
        start, end = rep["start_frame"], rep["end_frame"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(frames):
            raise ValueError("Repetition exceeds decoded frames or has invalid boundaries")
        period = frames[start:end]
        side = frames[0]["selected_side"]
        def values(joint):
            return np.array([r[f"{side}_{joint}_deg"] for r in period], dtype=float)
        def rom(data):
            good = data[np.isfinite(data)]
            return float(np.ptp(good)) if len(good) >= 2 else math.nan
        knee, hip = values("knee"), values("hip")
        row = {k: frames[0][k] for k in ("schema_version", "run_id", "video_id", "exercise")}
        row.update(rep_id=rep["rep_id"], start_frame=start, end_frame=end,
                   start_s=start / fps, end_s=end / fps, duration_s=(end - start) / fps,
                   boundary_source=boundary_source, complete=rep.get("complete", 0),
                   validity="unverified", selected_side=side,
                   knee_rom_raw_cycle_deg=rom(knee), hip_rom_raw_cycle_deg=rom(hip),
                   knee_valid_fraction=float(np.isfinite(knee).mean()),
                   hip_valid_fraction=float(np.isfinite(hip).mean()),
                   knee_interpolated_fraction=float(np.mean([r["knee_interpolated"] for r in period])))
        output.append(row)
    return output


def angle_correction_report(pose, min_visibility=0.5):
    """Paired old/new calculations on identical raw landmarks isolate coordinate effects."""
    result = {}
    for name, indices in JOINTS.items():
        deltas = []
        for landmarks in pose.landmarks:
            points = [pixel_point(landmarks[i], 1, 1, min_visibility) for i in indices]
            old = angle_deg(*points)
            new = landmark_angle(landmarks, indices, pose.metadata["width"], pose.metadata["height"], min_visibility)
            if math.isfinite(old) and math.isfinite(new):
                deltas.append(new - old)
        result[name] = dict(paired_frames=len(deltas),
                            mean_signed_delta_deg=float(np.mean(deltas)) if deltas else None,
                            mean_absolute_delta_deg=float(np.mean(np.abs(deltas))) if deltas else None,
                            max_absolute_delta_deg=float(np.max(np.abs(deltas))) if deltas else None)
    return result
