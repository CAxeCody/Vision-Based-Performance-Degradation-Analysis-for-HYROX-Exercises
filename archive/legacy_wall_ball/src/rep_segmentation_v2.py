"""HYROX Wall Ball: knee-guided *candidate* repetition segmentation (v2).

Unlike v1 (standing plateau center -> next standing plateau center), v2
places segment boundaries at the start of each squat descent:

    start of squat -> squat bottom -> full knee extension -> recovery/throw
    -> start of the NEXT squat

This keeps the likely throw/ball-flight interval with the preceding squat.
Important: knee angle alone CANNOT verify target contact or HYROX validity.
That will be a separate ball/target tracking module later.

INPUT (from analyze_knee.py):
    results/knee_angles.csv      frame,time_s,smoothed_deg,...
    results/detected_reps.csv    bottom_frame,...
    data/wall_ball1.mp4          optional, to export clips

OUTPUT (does not overwrite v1 outputs):
    results/rep_segmentation_v2.png
    results/rep_boundaries_v2.csv
    results/rep_features_v2.csv
    results/reps_v2/rep_001.mp4 ...

Run from project root:
    python src/rep_segmentation_v2.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
VIDEO = ROOT / "data" / "wall_ball1.mp4"
ANGLES_CSV = RESULTS / "knee_angles.csv"
BOTTOMS_CSV = RESULTS / "detected_reps.csv"

# Adjustable thresholds -- verify on video; these are not HYROX judging rules.
MIN_STANDING_ANGLE_DEG = 160.0   # Require visible knee extension before squat
PLATEAU_TOL_DEG = 4.0           # Within 4 degrees of observed standing maximum
MIN_DESCENT_DROP_DEG = 12.0     # Knee must bend at least 12 deg from standing max
MIN_KNEE_ROM_DEG = 40.0
MIN_CYCLE_S = 0.7
MAX_CYCLE_S = 7.0
MIN_EXTENSION_FRAMES = 1
EXPORT_CLIPS = True


def csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run src/analyze_knee.py first.")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def find_descent_onset(angle, left, bottom, fps):
    """Find last upright plateau immediately BEFORE a squat bottom.

    Knee angle is ~180 while standing, then falls on descent.
    We identify the last near-standing point after which an appreciable
    angle drop happens (not a random peak on the flat plateau).
    """
    # Keep a little space away from the bottom when searching for 'standing'.
    right = bottom - max(2, int(0.12 * fps))
    if right <= left + 3:
        return None
    candidates = np.arange(left, right)
    segment = angle[candidates]
    if len(segment) == 0 or not np.isfinite(segment).any():
        return None
    highest = float(np.nanmax(segment))
    if highest < MIN_STANDING_ANGLE_DEG:
        return None
    stand = candidates[segment >= max(MIN_STANDING_ANGLE_DEG, highest - PLATEAU_TOL_DEG)]
    if stand.size == 0:
        return None
    # Last point of the upright plateau, closest to descent.
    last_upright = int(stand[-1])
    # Ensure that a real descent follows rather than an end-of-video plateau.
    subsequent = angle[last_upright + 1:bottom + 1]
    if subsequent.size == 0 or np.nanmin(subsequent) > highest - MIN_DESCENT_DROP_DEG:
        return None
    return last_upright


def find_next_descent_onset(angle, last_bottom, fps):
    """Find a new squat's onset after the last bottom, if present on video."""
    left = last_bottom + max(2, int(0.12 * fps))
    if left >= len(angle) - 5:
        return None
    rest = angle[left:]
    high = float(np.nanmax(rest))
    if high < MIN_STANDING_ANGLE_DEG:
        return None
    high_idx = np.where(rest >= max(MIN_STANDING_ANGLE_DEG, high - PLATEAU_TOL_DEG))[0] + left
    if not len(high_idx):
        return None
    # End of *last* near-standing plateau prior to a substantial new descent.
    for j in high_idx[::-1]:
        future = angle[j + 1:]
        if future.size < max(3, int(0.10 * fps)):
            continue
        if np.nanmin(future) <= high - MIN_DESCENT_DROP_DEG:
            return int(j)
    return None


def first_full_extension(angle, bottom, end):
    """First frame on ascent that returns to an upright knee angle."""
    candidates = np.where(angle[bottom + 1:end] >= MIN_STANDING_ANGLE_DEG)[0]
    if len(candidates) < MIN_EXTENSION_FRAMES:
        return None
    return int(bottom + 1 + candidates[0])


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def export_clip(cap, path, first, last, fps, width, height):
    """Export [first,last) frames. Last is excluded."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(first))
    actual = 0
    for _ in range(int(last - first)):
        ok, img = cap.read()
        if not ok:
            break
        writer.write(img)
        actual += 1
    writer.release()
    if actual != last - first:
        print(f"WARNING: {path.name}: wrote {actual} frames, expected {last-first}")


def main():
    rows = csv_rows(ANGLES_CSV)
    detections = csv_rows(BOTTOMS_CSV)
    if not rows or not detections:
        raise ValueError("No knee angles or squat-bottom detections found")
    frame = np.asarray([int(r["frame"]) for r in rows], dtype=int)
    time = np.asarray([float(r["time_s"]) for r in rows])
    angle = np.asarray([float(r["smoothed_deg"]) for r in rows])
    if not np.array_equal(frame, np.arange(len(rows))):
        raise ValueError("Frame IDs must start at zero and be consecutive")
    if not np.all(np.isfinite(angle)) or not np.all(np.diff(time) > 0):
        raise ValueError("Expected finite angles and strictly increasing timestamps")
    fps_csv = 1.0 / float(np.median(np.diff(time)))
    bottoms = sorted({int(row["bottom_frame"]) for row in detections})
    bottoms = [b for b in bottoms if 0 < b < len(angle) - 1]
    if not bottoms:
        raise ValueError("No usable squat-bottom events")

    # One beginning-of-descent per known squat bottom.
    starts = []
    for i, bottom in enumerate(bottoms):
        left = 0 if i == 0 else bottoms[i-1] + 1
        starts.append(find_descent_onset(angle, left, bottom, fps_csv))
    # Additional next descent lets us close the final repetition cleanly.
    next_start = find_next_descent_onset(angle, bottoms[-1], fps_csv)

    reps, exclusions = [], []
    for i, bottom in enumerate(bottoms):
        start = starts[i]
        end = starts[i + 1] if i + 1 < len(starts) else next_start
        if start is None or end is None:
            exclusions.append((i + 1, "start or next descent not visible: incomplete cycle"))
            continue
        if not (start < bottom < end):
            exclusions.append((i + 1, "invalid event order"))
            continue
        extension = first_full_extension(angle, bottom, end)
        if extension is None:
            exclusions.append((i + 1, "full knee re-extension not seen"))
            continue
        duration = float(time[end] - time[start])
        min_ang = float(angle[bottom])
        max_ang = float(max(np.nanmax(angle[start:bottom + 1]), angle[extension]))
        rom = max_ang - min_ang
        if not (MIN_CYCLE_S <= duration <= MAX_CYCLE_S) or rom < MIN_KNEE_ROM_DEG:
            exclusions.append((i + 1, "implausible duration or knee ROM"))
            continue
        reps.append({
            "start": start, "bottom": bottom, "extension": extension, "end": end,
            "duration": duration,
            "descent": float(time[bottom] - time[start]),
            "ascent": float(time[extension] - time[bottom]),
            "recovery": float(time[end] - time[extension]),
            "bottom_angle": min_ang, "knee_rom": rom,
            # No ball tracking or target recognition is performed here.
            "target_hit": "NOT_CHECKED",
            "hyrox_valid_rep": "UNVERIFIED",
        })

    RESULTS.mkdir(exist_ok=True, parents=True)
    write_csv(RESULTS / "rep_boundaries_v2.csv",
              ["rep", "start_frame", "bottom_frame", "extension_frame", "end_frame",
               "start_s", "bottom_s", "extension_s", "end_s", "target_hit", "hyrox_valid_rep"],
              [[i, d["start"], d["bottom"], d["extension"], d["end"],
                *[round(float(time[d[e]]), 3) for e in ("start", "bottom", "extension", "end")],
                d["target_hit"], d["hyrox_valid_rep"]] for i, d in enumerate(reps, 1)])
    write_csv(RESULTS / "rep_features_v2.csv",
              ["rep", "cycle_duration_s", "descent_s", "ascent_to_extension_s",
               "recovery_to_next_squat_s", "bottom_knee_angle_deg", "knee_rom_deg"],
              [[i, *[round(d[k], 3) for k in ("duration", "descent", "ascent", "recovery", "bottom_angle", "knee_rom")]]
               for i, d in enumerate(reps, 1)])

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.plot(time, angle, color="steelblue", lw=2, label="Smoothed knee angle")
    for n, d in enumerate(reps, 1):
        ax.axvspan(time[d["start"]], time[d["end"]],
                   color="seagreen" if n % 2 else "royalblue", alpha=0.11)
        ax.axvline(time[d["start"]], color="slategray", ls="--", alpha=0.8)
        ax.scatter(time[d["start"]], angle[d["start"]], marker="^", color="darkorange", s=45, zorder=7)
        ax.scatter(time[d["bottom"]], angle[d["bottom"]], color="crimson", s=45, zorder=7)
        ax.scatter(time[d["extension"]], angle[d["extension"]], marker="s", color="purple", s=38, zorder=7)
        ax.text(time[d["bottom"]], angle[d["bottom"]] + 14, f"Rep {n}", ha="center", fontsize=10)
    if reps:
        ax.axvline(time[reps[-1]["end"]], color="slategray", ls="--", alpha=0.8)
    # Dummy markers for a clean legend.
    ax.plot([], [], "^", color="darkorange", label="Squat starts")
    ax.plot([], [], "o", color="crimson", label="Squat bottom")
    ax.plot([], [], "s", color="purple", label="Knee re-extension (throw proxy)")
    ax.set(xlabel="Time (seconds)", ylabel="Knee angle (degrees)",
           title=f"Wall Ball — Squat-onset Segmentation ({len(reps)} candidate cycles; target hits unverified)")
    ax.grid(alpha=0.22)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "rep_segmentation_v2.png", dpi=180)
    plt.close(fig)

    if EXPORT_CLIPS and VIDEO.is_file() and reps:
        cap = cv2.VideoCapture(str(VIDEO))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source video: {VIDEO}")
        fps_video = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if abs(fps_video - fps_csv) / max(fps_video, 1) > 0.05 or total_frames != len(rows):
            cap.release()
            raise ValueError("Video does not match CSV frames/FPS; use original data/wall_ball1.mp4")
        folder = RESULTS / "reps_v2"
        folder.mkdir(exist_ok=True)
        for i, rep in enumerate(reps, 1):
            export_clip(cap, folder / f"rep_{i:03d}.mp4",
                        rep["start"], rep["end"], fps_video, width, height)
        cap.release()
        print(f"Clips: {folder}")
    elif EXPORT_CLIPS and not VIDEO.is_file():
        print(f"Missing video {VIDEO}: wrote plot and CSV only")

    print(f"Detected squat bottoms: {len(bottoms)}")
    print(f"Candidate full cycles (squat onset to next squat onset): {len(reps)}")
    for i, d in enumerate(reps, 1):
        print(f"Rep {i}: {time[d['start']]:.2f}s -> {time[d['end']]:.2f}s, "
              f"bottom={time[d['bottom']]:.2f}s, extension={time[d['extension']]:.2f}s; "
              f"target contact NOT checked")
    for idx, reason in exclusions:
        print(f"Skipped bottom #{idx}: {reason}")
    print("Important: candidate motion cycles are NOT verified HYROX-valid reps.")


if __name__ == "__main__":
    main()
