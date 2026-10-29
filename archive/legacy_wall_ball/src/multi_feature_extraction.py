"""CIS 5810 HYROX: extract per-frame and per-repetition motion features.

Run AFTER analyze_knee.py and rep_segmentation_v2.py, from the project root:
    python src/multi_feature_extraction.py

Inputs:
    data/wall_ball1.mp4
    results/rep_boundaries_v2.csv
    results/knee_angles.csv (optional; helps keep the side used previously)

Outputs (does NOT replace previous baseline / segmentation outputs):
    results/multi_features_frames.csv
    results/multi_features_reps.csv
    results/multi_feature_timeseries.png
    results/multi_feature_per_rep.png

Important distinctions:
  - Angles and screen-space depth are 2D image measurements, affected by view.
  - Hip below knee in the image is only a proxy, NOT an official HYROX ruling.
  - Wrist elevation is NOT proof of ball release / target contact.
  - No AQA score or fatigue diagnosis is computed here.
"""

from pathlib import Path
import csv
import math

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "wall_ball1.mp4"
RESULTS = ROOT / "results"
BOUNDARIES_CSV = RESULTS / "rep_boundaries_v2.csv"
PRIOR_KNEE_CSV = RESULTS / "knee_angles.csv"

MIN_VISIBILITY = 0.50
MIN_GOOD_FRAME_FRACTION = 0.50  # flag low-confidence rep summaries


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_rows(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def angle_deg(a, b, c):
    """Angle ABC in 2D degrees, or NaN if landmarks are unreliable."""
    if any(point is None for point in (a, b, c)):
        return np.nan
    u, v = a - b, c - b
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm < 1e-8:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1, 1))))


def finite_range(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.max() - x.min()) if len(x) else np.nan


def finite_min(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.min()) if len(x) else np.nan


def finite_max(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.max()) if len(x) else np.nan


def round_if_finite(value, digits=3):
    return round(float(value), digits) if np.isfinite(value) else ""


def get_landmark(landmarks, enum, name):
    p = landmarks[enum[name].value]
    if (not np.isfinite(p.x) or not np.isfinite(p.y)
            or float(p.visibility) < MIN_VISIBILITY):
        return None
    return np.array([p.x, p.y], dtype=float)


def extract_one_side(landmarks, enum, side):
    """Return 2D features, preserving NaNs when any required landmark is missing."""
    points = {
        joint: get_landmark(landmarks, enum, f"{side}_{joint}")
        for joint in ("SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE")
    }
    shoulder, wrist, hip, knee, ankle = (
        points[k] for k in ("SHOULDER", "WRIST", "HIP", "KNEE", "ANKLE")
    )

    knee_deg = angle_deg(hip, knee, ankle)
    hip_deg = angle_deg(shoulder, hip, knee)

    # Image coordinates: +y is DOWN. Torso angle relative to image vertical.
    torso_lean = np.nan
    torso_length = np.nan
    if shoulder is not None and hip is not None:
        axis = shoulder - hip
        torso_length = float(np.linalg.norm(axis))
        if torso_length > 1e-8:
            torso_lean = float(np.degrees(np.arctan2(abs(axis[0]), abs(axis[1]))))

    # Normalize by torso pixel length for better size/zoom invariance.
    depth_proxy = np.nan
    wrist_above_shoulder = np.nan
    if np.isfinite(torso_length) and torso_length > 1e-8:
        if hip is not None and knee is not None:
            depth_proxy = float((hip[1] - knee[1]) / torso_length)
        if shoulder is not None and wrist is not None:
            wrist_above_shoulder = float((shoulder[1] - wrist[1]) / torso_length)

    return {
        "knee_deg": knee_deg,
        "hip_deg": hip_deg,
        "torso_lean_deg": torso_lean,
        "hip_minus_knee_y_over_torso": depth_proxy,
        "wrist_above_shoulder_over_torso": wrist_above_shoulder,
    }


def choose_side(per_frame, prior_csv):
    """Prefer the side used by the previous knee-angle analysis if available."""
    if prior_csv.is_file():
        prior = read_rows(prior_csv)
        if len(prior) == len(per_frame) and prior and all(
            k in prior[0] for k in ("left_knee_deg", "right_knee_deg")
        ):
            counts = {}
            for side in ("LEFT", "RIGHT"):
                key = f"{side.lower()}_knee_deg"
                counts[side] = sum(
                    bool(row.get(key, "")) and np.isfinite(float(row[key]))
                    for row in prior
                )
            return "LEFT" if counts["LEFT"] >= counts["RIGHT"] else "RIGHT"

    counts = {
        side: sum(np.isfinite(row[f"{side.lower()}_knee_deg"]) for row in per_frame)
        for side in ("LEFT", "RIGHT")
    }
    return "LEFT" if counts["LEFT"] >= counts["RIGHT"] else "RIGHT"


def assign_rep(frame, boundaries):
    """Return a rep ID for [start_frame,end_frame); outside reps -> blank."""
    for row in boundaries:
        if row["start_frame"] <= frame < row["end_frame"]:
            return row["rep"]
    return ""


def process_video(video_path, boundaries):
    # Import here to give a clear installation hint if MediaPipe is unavailable.
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is missing. Install the project's MediaPipe version "
            "in the same Python environment used for pose_estimation.py."
        ) from exc
    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "This script uses the legacy MediaPipe Pose API (mp.solutions.pose). "
            "Use mediapipe==0.10.21 as in the existing project."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot read video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        cap.release()
        raise ValueError("Cannot obtain FPS from the video")
    if max(row["end_frame"] for row in boundaries) > reported_count:
        cap.release()
        raise ValueError("Rep boundaries exceed video length. Check the source video.")

    sides = ("LEFT", "RIGHT")
    fields = ("knee_deg", "hip_deg", "torso_lean_deg",
              "hip_minus_knee_y_over_torso", "wrist_above_shoulder_over_torso")
    frames = []
    pose_api = mp.solutions.pose
    with pose_api.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            row = {"frame": frame_id, "time_s": round(frame_id / fps, 5)}
            for side in sides:
                vals = (
                    extract_one_side(result.pose_landmarks.landmark,
                                     pose_api.PoseLandmark, side)
                    if result.pose_landmarks else {k: np.nan for k in fields}
                )
                for key, value in vals.items():
                    row[f"{side.lower()}_{key}"] = value
            frames.append(row)
            frame_id += 1
    cap.release()
    if len(frames) < 3:
        raise ValueError("Too few frames in the video")
    if max(row["end_frame"] for row in boundaries) > len(frames):
        raise ValueError("Rep boundaries exceed decoded frames")
    return frames, fps, fields


def rep_summary(frame_rows, boundaries, side, fps):
    vals = lambda key, rows: np.array([r[key] for r in rows], dtype=float)
    output = []
    prefix = side.lower() + "_"
    for rep in boundaries:
        start, bottom, extension, end = (
            rep[k] for k in ("start_frame", "bottom_frame", "extension_frame", "end_frame")
        )
        period = frame_rows[start:end]
        squat_phase = frame_rows[start:extension + 1]
        if not period:
            continue
        keys = [prefix + k for k in ("knee_deg", "hip_deg", "torso_lean_deg",
                                     "hip_minus_knee_y_over_torso", "wrist_above_shoulder_over_torso")]
        knee, hip, lean, depth, wrist = [vals(k, period) for k in keys]
        depth_bottom = float(frame_rows[bottom][prefix + "hip_minus_knee_y_over_torso"])
        squat_leans = vals(prefix + "torso_lean_deg", squat_phase)
        # Explicitly distinguish proxy from official rule decision.
        if not np.isfinite(depth_bottom):
            depth_label = "UNVERIFIED"
        elif depth_bottom > 0:
            depth_label = "HIP_BELOW_KNEE_2D"
        else:
            depth_label = "HIP_NOT_BELOW_KNEE_2D"

        good = float(np.mean(np.isfinite(knee) & np.isfinite(hip)))
        summary = {
            "rep": rep["rep"],
            "start_frame": start,
            "bottom_frame": bottom,
            "extension_frame": extension,
            "end_frame": end,
            "start_s": round(frame_rows[start]["time_s"], 4),
            "bottom_s": round(frame_rows[bottom]["time_s"], 4),
            "extension_s": round(frame_rows[extension]["time_s"], 4),
            "end_s": round(end / fps, 4),
            "duration_s": round((end - start) / fps, 4),
            "descent_s": round((bottom - start) / fps, 4),
            "ascent_s": round((extension - bottom) / fps, 4),
            "knee_rom_deg": round_if_finite(finite_range(knee)),
            "hip_rom_deg": round_if_finite(finite_range(hip)),
            "min_knee_deg": round_if_finite(finite_min(knee)),
            "min_hip_deg": round_if_finite(finite_min(hip)),
            "max_torso_lean_squat_deg": round_if_finite(finite_max(squat_leans)),
            "depth_proxy_at_bottom": round_if_finite(depth_bottom, 4),
            "depth_2d_observation": depth_label,
            "wrist_height_range_torso": round_if_finite(finite_range(wrist), 4),
            "max_wrist_above_shoulder_torso": round_if_finite(finite_max(wrist), 4),
            "knee_hip_valid_frame_fraction": round(good, 3),
            "feature_reliability": "OK" if good >= MIN_GOOD_FRAME_FRACTION else "LOW_VISIBILITY",
            "target_hit": "NOT_CHECKED",
            "hyrox_valid_rep": "UNVERIFIED",
        }
        output.append(summary)
    return output


def plot_timeseries(frame_rows, boundaries, side, dest, fps):
    t = np.array([r["time_s"] for r in frame_rows], dtype=float)
    prefix = side.lower() + "_"
    def arr(key):
        return np.array([r[prefix + key] for r in frame_rows], dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(t, arr("knee_deg"), label="Knee angle", lw=1.4)
    axes[0].plot(t, arr("hip_deg"), label="Hip angle", lw=1.4)
    axes[0].set_ylabel("Angle (deg)")
    axes[0].legend()
    axes[1].plot(t, arr("torso_lean_deg"), label="Torso lean", color="tab:orange")
    axes[1].set_ylabel("Torso lean (deg)")
    axes[2].plot(t, arr("hip_minus_knee_y_over_torso"), label="Hip - knee vertical position")
    axes[2].axhline(0, color="gray", lw=1, ls="--")
    axes[2].set_ylabel("2D depth proxy\n(torso units)")
    axes[3].plot(t, arr("wrist_above_shoulder_over_torso"), label="Wrist elevation", color="tab:green")
    axes[3].axhline(0, color="gray", lw=1, ls="--")
    axes[3].set_ylabel("Wrist elevation\n(torso units)")
    axes[3].set_xlabel("Time (seconds)")
    for ax in axes:
        ax.grid(alpha=0.2)
        for i, rep in enumerate(boundaries):
            a = rep["start_frame"] / fps
            b = rep["end_frame"] / fps
            ax.axvspan(a, b, color="slategray", alpha=0.07 if i % 2 == 0 else 0.13)
            ax.axvline(a, ls="--", lw=0.8, color="gray", alpha=0.55)
    fig.suptitle(f"HYROX Wall Ball — Multi-feature Time Series ({side.lower()} side)")
    fig.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def plot_reps(reps, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("knee_rom_deg", "Knee ROM (deg)"),
        ("hip_rom_deg", "Hip ROM (deg)"),
        ("max_torso_lean_squat_deg", "Max torso lean during squat (deg)"),
        ("duration_s", "Rep duration (s)"),
    ]
    x = [r["rep"] for r in reps]
    for ax, (key, ylabel) in zip(axes.flat, specs):
        y = [float(r[key]) if r[key] != "" else np.nan for r in reps]
        ax.plot(x, y, "o-", lw=1.7)
        ax.set(xlabel="Rep index", ylabel=ylabel)
        ax.set_xticks(x)
        ax.grid(alpha=0.25)
    fig.suptitle("Wall Ball — Per-Rep Motion Features (not AQA scores)")
    fig.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    if not VIDEO.is_file():
        raise FileNotFoundError(f"Original video is missing: {VIDEO}")
    csv_reps = read_rows(BOUNDARIES_CSV)
    if not csv_reps:
        raise ValueError("rep_boundaries_v2.csv contains no repetitions")
    required = ("rep", "start_frame", "bottom_frame", "extension_frame", "end_frame")
    boundaries = []
    for row in csv_reps:
        if any(k not in row for k in required):
            raise ValueError(f"Expected columns: {required}")
        rep = {key: int(row[key]) for key in required}
        if not (0 <= rep["start_frame"] < rep["bottom_frame"]
                < rep["extension_frame"] < rep["end_frame"]):
            raise ValueError(f"Invalid rep boundary order: {rep}")
        boundaries.append(rep)
    boundaries.sort(key=lambda row: row["start_frame"])
    for before, after in zip(boundaries, boundaries[1:]):
        if before["end_frame"] > after["start_frame"]:
            raise ValueError("Overlapping rep boundaries in CSV")

    frames, fps, feature_names = process_video(VIDEO, boundaries)
    side = choose_side(frames, PRIOR_KNEE_CSV)
    prefix = side.lower() + "_"

    # Compute summaries and figures before converting missing values (NaN)
    # to empty CSV fields.
    reps = rep_summary(frames, boundaries, side, fps)
    RESULTS.mkdir(exist_ok=True, parents=True)
    plot_timeseries(frames, boundaries, side, RESULTS / "multi_feature_timeseries.png", fps)
    plot_reps(reps, RESULTS / "multi_feature_per_rep.png")

    for row in frames:
        row["selected_side"] = side
        row["rep"] = assign_rep(row["frame"], boundaries)
        for key in feature_names:
            row[key] = round_if_finite(row[prefix + key], 5)
        for other_side in ("left", "right"):
            for key in feature_names:
                col = other_side + "_" + key
                row[col] = round_if_finite(row[col], 5)

    frame_fields = (["frame", "time_s", "rep", "selected_side"] + list(feature_names)
                    + [f"{s}_{k}" for s in ("left", "right") for k in feature_names])
    rep_fields = list(reps[0].keys())
    write_rows(RESULTS / "multi_features_frames.csv", frame_fields, frames)
    write_rows(RESULTS / "multi_features_reps.csv", rep_fields, reps)
    print(f"Processed {len(frames)} frames at {fps:.3f} FPS; selected {side} side")
    print(f"Summarized {len(reps)} candidate repetitions (NOT verified HYROX-valid reps)")
    for row in reps:
        print(f"  Rep {row['rep']}: knee ROM={row['knee_rom_deg']} deg, "
              f"hip ROM={row['hip_rom_deg']} deg, "
              f"torso lean={row['max_torso_lean_squat_deg']} deg, "
              f"duration={row['duration_s']} s; "
              f"reliability={row['feature_reliability']}")
    print(f"Saved 2 CSVs and 2 plots in {RESULTS}")
    print("Depth is a 2D image proxy; ball/target contact NOT CHECKED; no AQA score yet.")


if __name__ == "__main__":
    main()
