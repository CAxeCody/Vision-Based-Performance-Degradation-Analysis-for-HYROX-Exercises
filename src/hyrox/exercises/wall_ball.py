"""Knee-guided Wall Ball candidate cycles, adapted from rep_segmentation_v2.

No ball observation or rule-validity decision is made. Unknown gaps split peak
detection and invalidate cycles; short explicitly filled gaps remain traceable.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.signal import find_peaks
from ..geometry import pixel_point
from ..signals import finite_runs
from ..schemas import IDENTITY, integer, number, boolean

NAME = "wall_ball"


@dataclass(frozen=True)
class WallBallConfig:
    smooth_s: float = 0.33
    min_rep_s: float = 0.65
    prominence_deg: float = 18.0
    min_standing_deg: float = 160.0
    plateau_tol_deg: float = 4.0
    descent_drop_deg: float = 12.0
    min_rom_deg: float = 40.0
    min_cycle_s: float = 0.7
    max_cycle_s: float = 7.0
    min_visibility: float = 0.5
    max_gap_s: float = 0.15
    min_good_fraction: float = 0.5

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Wall Ball parameters must be finite and nonnegative")
        if self.smooth_s <= 0 or self.min_cycle_s <= 0 or self.max_cycle_s < self.min_cycle_s:
            raise ValueError("Invalid temporal parameters")
        if self.min_visibility > 1 or self.min_good_fraction > 1:
            raise ValueError("Fractions must be within [0,1]")


def detect_bottoms(angle, fps, config=WallBallConfig()):
    """Detect minima inside finite runs; never replace missing angles with zero."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Positive FPS required")
    angle = np.asarray(angle, dtype=float)
    result = []
    edge = max(1, int(0.15 * fps))
    for start, end in finite_runs(np.isfinite(angle)):
        peaks, props = find_peaks(-angle[start:end],
                                  distance=max(1, int(config.min_rep_s * fps)),
                                  prominence=config.prominence_deg)
        for local, prominence in zip(peaks, props["prominences"]):
            frame = int(start + local)
            if edge <= frame < len(angle) - edge:
                result.append(dict(bottom_frame=frame, bottom_s=frame / fps,
                                   bottom_knee_deg=float(angle[frame]), prominence_deg=float(prominence)))
    return result


def descent_onset(angle, left, bottom, fps, config):
    # Do not search through an unfilled gap for a standing reference.
    missing = np.flatnonzero(~np.isfinite(angle[left:bottom + 1]))
    if len(missing):
        left += int(missing[-1]) + 1
    right = bottom - max(2, int(0.12 * fps))
    if right <= left + 3:
        return None
    candidates = np.arange(left, right)
    highest = float(np.max(angle[candidates]))
    if highest < config.min_standing_deg:
        return None
    stand = candidates[angle[candidates] >= max(config.min_standing_deg, highest - config.plateau_tol_deg)]
    if not len(stand):
        return None
    onset = int(stand[-1])
    if np.min(angle[onset + 1:bottom + 1]) > highest - config.descent_drop_deg:
        return None
    return onset


def next_descent_onset(angle, bottom, fps, config):
    left = bottom + max(2, int(0.12 * fps))
    if left >= len(angle) - 5:
        return None
    # Only the contiguous visible tail is eligible to close the last cycle.
    missing = np.flatnonzero(~np.isfinite(angle[bottom:]))
    end = bottom + int(missing[0]) if len(missing) else len(angle)
    if end <= left:
        return None
    high = float(np.max(angle[left:end]))
    if high < config.min_standing_deg:
        return None
    candidates = np.flatnonzero(angle[left:end] >= max(config.min_standing_deg, high - config.plateau_tol_deg)) + left
    for frame in candidates[::-1]:
        future = angle[frame + 1:end]
        if len(future) >= max(3, int(0.10 * fps)) and np.min(future) <= high - config.descent_drop_deg:
            return int(frame)
    return None


def segment_signal(angle, fps, config=WallBallConfig()):
    """Return bottom candidates, accepted event intervals, and explicit exclusions."""
    angle = np.asarray(angle, dtype=float)
    bottoms = detect_bottoms(angle, fps, config)
    starts = [descent_onset(angle, 0 if i == 0 else bottoms[i-1]["bottom_frame"] + 1,
                            b["bottom_frame"], fps, config) for i, b in enumerate(bottoms)]
    tail = next_descent_onset(angle, bottoms[-1]["bottom_frame"], fps, config) if bottoms else None
    intervals, excluded = [], []
    for i, candidate in enumerate(bottoms):
        start = starts[i]
        end = starts[i + 1] if i + 1 < len(starts) else tail
        bottom = candidate["bottom_frame"]
        reason = None
        extension = None
        if start is None or end is None:
            reason = "start or next descent not visible: incomplete cycle"
        elif not start < bottom < end:
            reason = "invalid event order"
        elif not np.isfinite(angle[start:end + 1]).all():
            reason = "unfilled pose gap within cycle"
        else:
            candidates = np.flatnonzero(angle[bottom + 1:end] >= config.min_standing_deg)
            if not len(candidates):
                reason = "full knee re-extension not observed"
            else:
                extension = bottom + 1 + int(candidates[0])
                rom = max(float(np.max(angle[start:bottom + 1])), float(angle[extension])) - angle[bottom]
                if not config.min_cycle_s <= (end - start) / fps <= config.max_cycle_s or rom < config.min_rom_deg:
                    reason = "implausible duration or knee ROM"
        if reason:
            excluded.append(dict(candidate_id=i + 1, bottom_frame=bottom, reason=reason))
        else:
            intervals.append(dict(rep_id=len(intervals) + 1, candidate_id=i + 1,
                                  start_frame=start, bottom_frame=bottom, extension_frame=extension,
                                  end_frame=end, complete=1))
    return dict(bottoms=bottoms, boundaries=intervals, exclusions=excluded)


def segment_repetitions(pose, frames, config=WallBallConfig()):
    return segment_signal([r["knee_smoothed_deg"] for r in frames], pose.metadata["fps"], config)


EXTRA_FEATURES = ("torso_lean_deg", "depth_torso", "wrist_height_torso")
FRAME_EXTRA_FIELDS = IDENTITY + ("frame_index", "timestamp_s", "selected_side") + tuple(
    f"{side}_{name}" for side in ("left", "right") for name in EXTRA_FEATURES) + tuple(
    f"{side}_{joint}_visibility" for side in ("left", "right")
    for joint in ("shoulder", "wrist", "hip", "knee", "ankle"))
REP_EXTRA_FIELDS = IDENTITY + ("rep_id", "bottom_frame", "extension_frame", "descent_s", "ascent_s",
    "recovery_s", "bottom_knee_smoothed_deg", "min_knee_raw_cycle_deg", "min_hip_raw_cycle_deg",
    "depth_at_bottom_torso", "depth_observation",
    "max_torso_lean_squat_deg", "wrist_height_range_torso", "max_wrist_height_torso",
    "torso_valid_fraction", "depth_valid_fraction", "wrist_valid_fraction", "knee_hip_valid_fraction",
    "events_interpolated", "feature_reliability", "target_hit")


def extract_frame_features(pose, frames, config=WallBallConfig()):
    """Raw bilateral extras; normalized coordinates only in explicit comparison control."""
    rows = []
    for frame, (landmarks, common) in enumerate(zip(pose.landmarks, frames)):
        row = {k: common[k] for k in IDENTITY + ("selected_side",)}
        row.update(frame_index=frame, timestamp_s=common["timestamp_s"])
        for side, offset in (("left", 0), ("right", 1)):
            indices = dict(shoulder=11+offset, wrist=15+offset, hip=23+offset, knee=25+offset, ankle=27+offset)
            points = {name: pixel_point(landmarks[idx], pose.metadata["width"], pose.metadata["height"],
                                       config.min_visibility) for name, idx in indices.items()}
            for name, idx in indices.items():
                row[f"{side}_{name}_visibility"] = float(landmarks[idx, 3])
            lean = depth = wrist = math.nan
            shoulder, hip, knee, hand = (points[k] for k in ("shoulder", "hip", "knee", "wrist"))
            if shoulder is not None and hip is not None:
                axis = np.asarray(shoulder) - hip
                length = np.linalg.norm(axis)
                if length > 1e-8:
                    lean = float(np.degrees(np.arctan2(abs(axis[0]), abs(axis[1]))))
                    if knee is not None:
                        depth = float((hip[1] - knee[1]) / length)
                    if hand is not None:
                        wrist = float((shoulder[1] - hand[1]) / length)
            row.update({f"{side}_torso_lean_deg": lean, f"{side}_depth_torso": depth,
                        f"{side}_wrist_height_torso": wrist})
        rows.append(row)
    return rows


def summarize_features(frames, extras, boundaries, fps, config=WallBallConfig()):
    rows = []
    for rep in boundaries:
        start, bottom, extension, end = (rep[k] for k in ("start_frame", "bottom_frame", "extension_frame", "end_frame"))
        if not 0 <= start < bottom < extension < end <= len(frames) or len(extras) != len(frames):
            raise ValueError("Invalid Wall Ball event order or frame tables")
        side = frames[0]["selected_side"]
        values = {name: np.array([r[f"{side}_{name}"] for r in extras[start:end]]) for name in EXTRA_FEATURES}
        def statistic(data, operation):
            good = data[np.isfinite(data)]
            minimum = 2 if operation is np.ptp else 1
            return float(operation(good)) if len(good) >= minimum else math.nan
        lean_squat = np.array([r[f"{side}_torso_lean_deg"] for r in extras[start:extension+1]])
        depth = extras[bottom][f"{side}_depth_torso"]
        event_filled = any(frames[f]["knee_interpolated"] for f in (start, bottom, extension, end)) if end < len(frames) else True
        # Also flag interpolation within smoothing support of an event.
        radius = max(5, round(config.smooth_s * fps)) // 2
        event_filled |= any(frames[j]["knee_interpolated"] for f in (start, bottom, extension, end)
                            for j in range(max(0, f-radius), min(len(frames), f+radius+1)))
        joint_valid = np.mean([np.isfinite(r["knee_raw_deg"]) and np.isfinite(r[f"{side}_hip_deg"])
                               for r in frames[start:end]])
        fractions = {name: float(np.isfinite(data).mean()) for name, data in values.items()}
        reliable = min([joint_valid, *fractions.values()]) >= config.min_good_fraction
        row = {k: frames[0][k] for k in IDENTITY}
        row.update(rep_id=rep["rep_id"], bottom_frame=bottom, extension_frame=extension,
                   descent_s=(bottom-start)/fps, ascent_s=(extension-bottom)/fps, recovery_s=(end-extension)/fps,
                   bottom_knee_smoothed_deg=frames[bottom]["knee_smoothed_deg"],
                   min_knee_raw_cycle_deg=statistic(np.array([r["knee_raw_deg"] for r in frames[start:end]]), np.min),
                   min_hip_raw_cycle_deg=statistic(np.array([r[f"{side}_hip_deg"] for r in frames[start:end]]), np.min),
                   depth_at_bottom_torso=depth,
                   depth_observation="UNVERIFIED" if not np.isfinite(depth) else (
                       "HIP_BELOW_KNEE_2D" if depth > 0 else "HIP_NOT_BELOW_KNEE_2D"),
                   max_torso_lean_squat_deg=statistic(lean_squat, np.max),
                   wrist_height_range_torso=statistic(values["wrist_height_torso"], np.ptp),
                   max_wrist_height_torso=statistic(values["wrist_height_torso"], np.max),
                   torso_valid_fraction=fractions["torso_lean_deg"], depth_valid_fraction=fractions["depth_torso"],
                   wrist_valid_fraction=fractions["wrist_height_torso"], knee_hip_valid_fraction=float(joint_valid),
                   events_interpolated=int(event_filled), feature_reliability=("LOW_VISIBILITY" if not reliable else
                       "REVIEW_INTERPOLATED_EVENTS" if event_filled else "OK"), target_hit="NOT_CHECKED")
        rows.append(row)
    return rows


def validate_extras(rows, kind):
    """Validate strict keyed supplement tables; common schemas remain v1.0 unchanged."""
    if kind not in {"frames", "repetitions"}:
        raise ValueError("Unknown Wall Ball supplement kind")
    fields = FRAME_EXTRA_FIELDS if kind == "frames" else REP_EXTRA_FIELDS
    identity, ids, previous_time = None, set(), -1.
    for i, row in enumerate(rows):
        if set(row) != set(fields):
            raise ValueError("Wall Ball supplement schema mismatch")
        if row["exercise"] != "wall_ball" or row["schema_version"] != "1.0":
            raise ValueError("Invalid supplement identity")
        current = tuple(row[k] for k in IDENTITY)
        if not row["run_id"] or not row["video_id"] or (identity is not None and current != identity):
            raise ValueError("Missing or mixed supplement identity")
        identity = current
        if kind == "frames":
            if integer(row["frame_index"], "frame_index") != i:
                raise ValueError("Nonconsecutive supplement frames")
            timestamp = number(row["timestamp_s"], "timestamp_s")
            if timestamp < 0 or timestamp <= previous_time or row["selected_side"] not in {"left", "right"}:
                raise ValueError("Invalid supplement timestamp/side")
            previous_time = timestamp
            for name in fields[7:]:
                value = number(row[name], name, optional=True)
                if value is not None and ((name.endswith("visibility") and not 0 <= value <= 1) or
                                          (name.endswith("lean_deg") and not 0 <= value <= 90)):
                    raise ValueError("Supplement measurement out of bounds")
        else:
            for name in ("rep_id", "bottom_frame", "extension_frame"):
                integer(row[name], name)
            rep_id = integer(row["rep_id"], "rep_id")
            if rep_id < 1 or rep_id in ids or int(row["bottom_frame"]) >= int(row["extension_frame"]):
                raise ValueError("Invalid supplement rep ID or event order")
            ids.add(rep_id)
            boolean(row["events_interpolated"], "events_interpolated")
            if row["feature_reliability"] not in {"OK", "LOW_VISIBILITY", "REVIEW_INTERPOLATED_EVENTS"} or row["target_hit"] != "NOT_CHECKED":
                raise ValueError("Unsupported reliability/target state")
            if row["depth_observation"] not in {"UNVERIFIED", "HIP_BELOW_KNEE_2D", "HIP_NOT_BELOW_KNEE_2D"}:
                raise ValueError("Unsupported depth observation")
            for name in ("descent_s", "ascent_s", "recovery_s"):
                if number(row[name], name) <= 0:
                    raise ValueError("Phase durations must be positive")
            for name in fields[7:]:
                if name in {"depth_observation", "feature_reliability", "target_hit", "events_interpolated"}:
                    continue
                value = number(row[name], name, optional=True)
                if name.endswith("fraction") and (value is None or not 0 <= value <= 1):
                    raise ValueError("Invalid supplement coverage")


def export_extras(output, frames, extras, reps, rep_extras):
    """Cross-table validation and exclusive export of keyed Wall Ball supplements."""
    from ..exports import write_table
    if len(frames) != len(extras) or len(reps) != len(rep_extras):
        raise ValueError("Supplement table length mismatch")
    for common, extra in zip(frames, extras):
        if any(common[k] != extra[k] for k in IDENTITY + ("frame_index", "timestamp_s", "selected_side")):
            raise ValueError("Frame supplement join mismatch")
    for common, extra in zip(reps, rep_extras):
        if any(common[k] != extra[k] for k in IDENTITY + ("rep_id",)):
            raise ValueError("Repetition supplement join mismatch")
        if not common["start_frame"] < extra["bottom_frame"] < extra["extension_frame"] < common["end_frame"]:
            raise ValueError("Invalid event interval join")
    write_table(output / "wall_ball_frames.csv", extras, FRAME_EXTRA_FIELDS, lambda rows: validate_extras(rows, "frames"))
    write_table(output / "wall_ball_repetitions.csv", rep_extras, REP_EXTRA_FIELDS, lambda rows: validate_extras(rows, "repetitions"))


def analyze(pose, frames, options):
    """ExerciseModule adapter; Wall Ball rules remain entirely in this module."""
    from ..contracts import ExerciseResult, Supplement
    config = WallBallConfig(min_visibility=options.min_visibility, max_gap_s=options.max_gap_s,
                            smooth_s=options.smooth_s)
    events = segment_repetitions(pose, frames, config)
    extras = extract_frame_features(pose, frames, config)
    rep_extras = summarize_features(frames, extras, events["boundaries"], pose.metadata["fps"], config)
    return ExerciseResult(events["boundaries"], events, [
        Supplement("wall_ball_frames.csv", "frames", FRAME_EXTRA_FIELDS, extras,
                   lambda rows: validate_extras(rows, "frames")),
        Supplement("wall_ball_repetitions.csv", "repetitions", REP_EXTRA_FIELDS, rep_extras,
                   lambda rows: validate_extras(rows, "repetitions")),
    ], asdict(config))
