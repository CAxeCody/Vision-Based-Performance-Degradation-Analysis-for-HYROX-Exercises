"""Shared machinery for continuous, alternating-limb exercises (sled push / sled pull).

Wall Ball and lunges have natural discrete repetitions with a clear bottom. Sleds do not:
the athlete produces a long train of alternating steps (push) or hand-over-hand strokes
(pull). The "repetition" here is therefore one cycle of an alternating-limb separation
signal, measured peak to peak:

    push: |left ankle x - right ankle x|   (one peak per step)
    pull: |left wrist x - right wrist x|   (one peak per hand-over-hand exchange)

The signal is divided by a video-level torso length (shoulder-mid to hip-mid, pixels), so
it is dimensionless and tolerates different camera distances. All thresholds are
engineering choices, not HYROX rules. This is movement segmentation, not sled detection,
load verification, lane/turn detection, or athlete identity tracking.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.signal import find_peaks
from ..contracts import ExerciseResult, Supplement
from ..geometry import landmark_angle
from ..schemas import IDENTITY, integer, number, boolean
from ..signals import finite_runs, interpolate_short_gaps, smooth_finite_runs
from .sandbag_lunge import in_image

SIDES = ("left", "right")
# (left triplet, right triplet) in MediaPipe indices; angle is at the middle landmark.
JOINTS = {"knee": ((23, 25, 27), (24, 26, 28)),
          "hip": ((11, 23, 25), (12, 24, 26)),
          "elbow": ((11, 13, 15), (12, 14, 16))}
DIRECTIONS = {"left_to_right", "right_to_left", "stationary", "unknown"}
RELIABILITY = {"OK", "LOW_VISIBILITY", "REVIEW_INTERPOLATED_EVENTS"}


@dataclass(frozen=True)
class CycleConfig:
    min_visibility: float = 0.5
    max_gap_s: float = 0.15
    smooth_s: float = 0.33
    min_cycle_s: float = 0.25          # shortest plausible step / stroke
    max_cycle_s: float = 3.0           # longer peak-to-peak gaps are excluded, not merged
    prominence_torso: float = 0.15     # peak must stand this many torso lengths above its trough
    stationary_torso: float = 0.05     # |net hip travel| below this per cycle = stationary
    min_good_fraction: float = 0.7
    min_scale_frames: int = 10
    elbow_rom_difference_deg: float = 15.0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Cycle parameters must be finite and nonnegative")
        if self.smooth_s <= 0 or self.min_cycle_s <= 0 or self.max_cycle_s < self.min_cycle_s:
            raise ValueError("Invalid cycle temporal parameters")
        if self.min_visibility > 1 or self.min_good_fraction > 1 or self.prominence_torso <= 0:
            raise ValueError("Invalid cycle fractions or prominence")


FRAME_FIELDS = IDENTITY + (
    "frame_index", "timestamp_s", "separation_torso_raw", "separation_torso_smoothed",
    "separation_interpolated", "torso_lean_deg", "hip_mid_x_torso",
) + tuple(f"{s}_{j}_deg" for j in JOINTS for s in SIDES)

BASE_REP_FIELDS = IDENTITY + (
    "rep_id", "start_frame", "trough_frame", "end_frame", "duration_s", "rate_per_min",
    "peak_separation_torso", "trough_separation_torso", "separation_amplitude_torso",
    "separation_valid_fraction", "mean_torso_lean_deg", "max_torso_lean_deg",
    "travel_direction", "hip_travel_torso", "hip_speed_torso_per_s",
    "events_interpolated", "feature_reliability",
)


def _in(points_landmarks, indices, config):
    return in_image(points_landmarks, indices, config.min_visibility)


def build_frame_table(pose, frames, pair, config):
    """Per-frame gated measurements. Returns (rows, torso_length_px or NaN)."""
    fps, w, h = pose.metadata["fps"], pose.metadata["width"], pose.metadata["height"]
    n, lm = len(frames), pose.landmarks
    ok = lambda i, idx: bool(pose.detected[i]) and _in(lm[i], idx, config)
    torso_len, lean = np.full(n, math.nan), np.full(n, math.nan)
    for i in range(n):
        if ok(i, (11, 12, 23, 24)):
            shoulder = np.array([lm[i, (11, 12), 0].mean() * w, lm[i, (11, 12), 1].mean() * h])
            hip = np.array([lm[i, (23, 24), 0].mean() * w, lm[i, (23, 24), 1].mean() * h])
            axis = shoulder - hip
            length = float(np.hypot(*axis))
            if length > 1e-8:
                torso_len[i] = length
                lean[i] = float(np.degrees(np.arctan2(abs(axis[0]), abs(axis[1]))))
    seen = np.isfinite(torso_len)
    scale = float(np.median(torso_len[seen])) if seen.sum() >= config.min_scale_frames else math.nan

    raw, hip_x = np.full(n, math.nan), np.full(n, math.nan)
    if math.isfinite(scale):
        for i in range(n):
            if ok(i, pair):
                raw[i] = abs(lm[i, pair[0], 0] - lm[i, pair[1], 0]) * w / scale
            if ok(i, (23, 24)):
                hip_x[i] = lm[i, (23, 24), 0].mean() * w / scale
    filled, flags = interpolate_short_gaps(raw, int(config.max_gap_s * fps))
    smooth = np.clip(smooth_finite_runs(filled, fps, config.smooth_s), 0, None)

    rows = []
    for i in range(n):
        row = {**{k: frames[i][k] for k in IDENTITY}, "frame_index": i,
               "timestamp_s": frames[i]["timestamp_s"],
               "separation_torso_raw": float(raw[i]), "separation_torso_smoothed": float(smooth[i]),
               "separation_interpolated": int(flags[i]), "torso_lean_deg": float(lean[i]),
               "hip_mid_x_torso": float(hip_x[i])}
        for joint, triplets in JOINTS.items():
            for side, idx in zip(SIDES, triplets):
                row[f"{side}_{joint}_deg"] = (landmark_angle(lm[i], idx, w, h, config.min_visibility)
                                              if ok(i, idx) else math.nan)
        rows.append(row)
    return rows, scale


def segment_cycles(signal, fps, config=CycleConfig()):
    """Peak-to-peak cycles inside finite runs. Gaps split cycles; they are never bridged.

    A cycle is [peak_i, peak_{i+1}); the trough is the minimum between the two peaks.
    Slow cycles are excluded with a reason rather than silently merged or dropped.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("One-dimensional signal and positive FPS required")
    peaks_out, boundaries, exclusions = [], [], []
    gaps = [dict(start_frame=int(a), end_frame=int(b), reason="separation signal unavailable")
            for a, b in finite_runs(~np.isfinite(signal))]
    for a, b in finite_runs(np.isfinite(signal)):
        found, _ = find_peaks(signal[a:b], distance=max(3, round(config.min_cycle_s * fps)),
                              prominence=config.prominence_torso)
        found = [int(a + p) for p in found]
        peaks_out += [dict(peak_frame=p, peak_s=p / fps, separation_torso=float(signal[p])) for p in found]
        for p, q in zip(found[:-1], found[1:]):
            duration = (q - p) / fps
            if not config.min_cycle_s <= duration <= config.max_cycle_s:
                exclusions.append(dict(start_frame=p, end_frame=q, reason="implausible cycle duration"))
                continue
            trough = int(p + 1 + np.argmin(signal[p + 1:q]))
            boundaries.append(dict(rep_id=len(boundaries) + 1, start_frame=p, trough_frame=trough,
                                   end_frame=q, complete=1))
    return dict(peaks=peaks_out, boundaries=boundaries, exclusions=exclusions, unavailable_intervals=gaps)


def _arr(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def summarize_cycles(extras, boundaries, fps, config, specific_fn, ctx):
    n = len(extras)
    radius = max(5, round(config.smooth_s * fps))
    radius = (radius + 1 - radius % 2) // 2
    out = []
    for rep in boundaries:
        s, t, e = rep["start_frame"], rep["trough_frame"], rep["end_frame"]
        window = extras[s:e]
        raw = _arr(window, "separation_torso_raw")
        lean = _arr(window, "torso_lean_deg")
        lean = lean[np.isfinite(lean)]
        hip_x = _arr(extras[s:e + 1], "hip_mid_x_torso")
        hip_x = hip_x[np.isfinite(hip_x)]
        net, direction = math.nan, "unknown"
        if len(hip_x) >= 2:
            net = float(hip_x[-1] - hip_x[0])
            direction = ("stationary" if abs(net) < config.stationary_torso else
                         "left_to_right" if net > 0 else "right_to_left")
        duration = (e - s) / fps
        peak = extras[s]["separation_torso_smoothed"]
        trough = extras[t]["separation_torso_smoothed"]
        near = [j for f in (s, t, e) for j in range(max(0, f - radius), min(n, f + radius + 1))]
        interpolated = any(extras[j]["separation_interpolated"] for j in near)
        coverage = float(np.isfinite(raw).mean())
        row = {k: extras[0][k] for k in IDENTITY}
        row.update(rep_id=rep["rep_id"], start_frame=s, trough_frame=t, end_frame=e,
                   duration_s=duration, rate_per_min=60.0 / duration,
                   peak_separation_torso=peak, trough_separation_torso=trough,
                   separation_amplitude_torso=peak - trough, separation_valid_fraction=coverage,
                   mean_torso_lean_deg=float(lean.mean()) if len(lean) else math.nan,
                   max_torso_lean_deg=float(lean.max()) if len(lean) else math.nan,
                   travel_direction=direction,
                   hip_travel_torso=abs(net) if math.isfinite(net) else math.nan,
                   hip_speed_torso_per_s=abs(net) / duration if math.isfinite(net) else math.nan,
                   events_interpolated=int(interpolated),
                   feature_reliability=("LOW_VISIBILITY" if coverage < config.min_good_fraction else
                                        "REVIEW_INTERPOLATED_EVENTS" if interpolated else "OK"))
        row.update(specific_fn(extras, rep, direction, ctx))
        out.append(row)
    return out


def _bounds(name):
    if name.endswith("_fraction"):
        return 0, 1
    if "torso_lean" in name:
        return 0, 90
    if name.endswith("_deg"):
        return 0, 180
    return 0, None


def validate_extras(rows, kind, name, fields, strings, required):
    """Strict supplement contract; `strings` maps string columns to allowed values."""
    ints = {"frame_index"} if kind == "frames" else {"rep_id", "start_frame", "trough_frame", "end_frame"}
    bools = {"separation_interpolated"} if kind == "frames" else {"events_interpolated"}
    identity, ids, previous_time, previous_end = None, set(), -1.0, 0
    for i, row in enumerate(rows):
        if set(row) != set(fields):
            raise ValueError(f"{name} supplement schema mismatch")
        current = tuple(row[k] for k in IDENTITY)
        if row["exercise"] != name or row["schema_version"] != "1.0" or not row["run_id"] or not row["video_id"]:
            raise ValueError(f"Invalid {name} supplement identity")
        if identity is not None and current != identity:
            raise ValueError(f"Mixed {name} supplement identities")
        identity = current
        if kind == "frames":
            if integer(row["frame_index"], "frame_index") != i:
                raise ValueError("Nonconsecutive frames")
            stamp = number(row["timestamp_s"], "timestamp_s")
            if stamp < 0 or stamp <= previous_time:
                raise ValueError("Invalid timestamp")
            previous_time = stamp
        else:
            rep_id = integer(row["rep_id"], "rep_id")
            if rep_id < 1 or rep_id in ids:
                raise ValueError("Invalid rep ID")
            ids.add(rep_id)
            start, trough, end = (integer(row[k], k) for k in ("start_frame", "trough_frame", "end_frame"))
            if not previous_end <= start < trough < end:
                raise ValueError("Invalid cycle event order")
            previous_end = end
        for field in fields:
            if field in IDENTITY or field in ints or field == "timestamp_s":
                continue
            if field in bools:
                boolean(row[field], field)
            elif field in strings:
                if row[field] not in strings[field]:
                    raise ValueError(f"Invalid {field}: {row[field]!r}")
            else:
                value = number(row[field], field, optional=field not in required)
                low, high = _bounds(field)
                if value is not None and (value < low or (high is not None and value > high)):
                    raise ValueError(f"{field} out of bounds")
        if kind == "repetitions" and number(row["duration_s"], "duration_s") <= 0:
            raise ValueError("Invalid cycle duration")


def analyze_cyclic(name, pair, pose, frames, options, specific_fn, specific_fields,
                   strings, required, defaults, parameters):
    config = CycleConfig(min_visibility=options.min_visibility, max_gap_s=options.max_gap_s,
                         smooth_s=options.smooth_s, **defaults)
    extras, scale = build_frame_table(pose, frames, pair, config)
    fps = pose.metadata["fps"]
    events = segment_cycles([r["separation_torso_smoothed"] for r in extras], fps, config)
    reps = summarize_cycles(extras, events["boundaries"], fps, config, specific_fn,
                            dict(pose=pose, config=config))
    events["torso_length_px"] = float(scale) if math.isfinite(scale) else None
    rep_fields = BASE_REP_FIELDS + specific_fields
    all_strings = {"travel_direction": DIRECTIONS, "feature_reliability": RELIABILITY, **strings}
    req = {"duration_s", "rate_per_min", "separation_valid_fraction", *required}
    return ExerciseResult(events["boundaries"], events, [
        Supplement(f"{name}_frames.csv", "frames", FRAME_FIELDS, extras,
                   lambda rows: validate_extras(rows, "frames", name, FRAME_FIELDS, {}, set())),
        Supplement(f"{name}_repetitions.csv", "repetitions", rep_fields, reps,
                   lambda rows: validate_extras(rows, "repetitions", name, rep_fields, all_strings, req)),
    ], dict(asdict(config), detector_version="alternating_limb_separation_v1",
            amplitude_caveat=("separation_amplitude_torso (peak minus trough) is biased low at high cadence by "
                              "smoothing; compare cycles with peak_separation_torso instead"), **parameters))
