"""Conservative walking-lunge baseline; one descent/recovery is one repetition.

Requires bilateral in-image knee observations. This is movement segmentation,
not sandbag recognition, knee-contact verification, or athlete identity tracking.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.signal import find_peaks
from ..contracts import ExerciseResult, Supplement
from ..geometry import pixel_point
from ..signals import finite_runs, interpolate_short_gaps, smooth_finite_runs
from ..schemas import IDENTITY, integer, number, boolean

NAME = "sandbag_lunge"
SIDES = ("left", "right")


@dataclass(frozen=True)
class LungeConfig:
    min_visibility: float = 0.5
    max_gap_s: float = 0.15
    smooth_s: float = 0.33
    min_rep_s: float = 0.65
    prominence_deg: float = 20.0
    standing_deg: float = 155.0
    bottom_max_deg: float = 140.0
    min_rom_deg: float = 25.0
    min_cycle_s: float = 0.6
    max_cycle_s: float = 8.0
    min_good_fraction: float = 0.7
    leading_hip_difference_deg: float = 15.0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Lunge parameters must be finite and nonnegative")
        if self.smooth_s <= 0 or self.min_rep_s <= 0 or self.min_cycle_s <= 0 or self.max_cycle_s < self.min_cycle_s:
            raise ValueError("Invalid lunge temporal parameters")
        if self.min_visibility > 1 or self.min_good_fraction > 1:
            raise ValueError("Invalid lunge fractions")
        if not 0 < self.bottom_max_deg < self.standing_deg <= 180 or self.min_rom_deg > 180:
            raise ValueError("Invalid lunge angle thresholds")


FRAME_FIELDS = IDENTITY + ("frame_index", "timestamp_s") + tuple(
    f"{s}_{name}" for s in SIDES for name in (
        "knee_observed_deg", "knee_smoothed_deg", "knee_interpolated", "torso_lean_deg")) + (
    "bilateral_knee_deg",)
REP_FIELDS = IDENTITY + ("rep_id", "start_frame", "bottom_frame", "extension_frame", "end_frame",
    "descent_s", "ascent_s", "leading_leg", "leading_leg_source") + tuple(
    f"{s}_{name}" for s in SIDES for name in (
        "min_knee_deg", "knee_rom_deg", "knee_valid_fraction", "max_torso_lean_deg")) + (
    "events_interpolated", "feature_reliability")


def in_image(landmarks, indices, visibility):
    points = landmarks[list(indices)]
    return bool(np.isfinite(points[:, :2]).all() and
                ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all() and
                np.isfinite(points[:, 3]).all() and (points[:, 3] >= visibility).all())


def extract_frame_features(pose, frames, config=LungeConfig()):
    fps = pose.metadata["fps"]
    rows = [{**{k: r[k] for k in IDENTITY}, "frame_index": i,
             "timestamp_s": r["timestamp_s"]} for i, r in enumerate(frames)]
    for side, offset in zip(SIDES, (0, 1)):
        raw = np.array([r[f"{side}_knee_deg"] if pose.detected[i] and
            in_image(pose.landmarks[i], (23+offset, 25+offset, 27+offset), config.min_visibility)
            else math.nan for i, r in enumerate(frames)])
        filled, flags = interpolate_short_gaps(raw, int(config.max_gap_s * fps))
        smooth = np.clip(smooth_finite_runs(filled, fps, config.smooth_s), 0, 180)
        for i, row in enumerate(rows):
            lean = math.nan
            lm = pose.landmarks[i]
            if pose.detected[i] and in_image(lm, (11+offset, 23+offset), config.min_visibility):
                shoulder, hip = [pixel_point(lm[j], pose.metadata["width"], pose.metadata["height"],
                                             config.min_visibility) for j in (11+offset, 23+offset)]
                axis = np.asarray(shoulder) - hip
                if np.linalg.norm(axis) > 1e-8:
                    lean = float(np.degrees(np.arctan2(abs(axis[0]), abs(axis[1]))))
            row.update({f"{side}_knee_observed_deg": float(raw[i]),
                        f"{side}_knee_smoothed_deg": float(smooth[i]),
                        f"{side}_knee_interpolated": int(flags[i]), f"{side}_torso_lean_deg": lean})
    for row in rows:
        # Both legs must be flexed to form a bottom; one straight leg is a transition.
        row["bilateral_knee_deg"] = float(np.maximum(row["left_knee_smoothed_deg"],
                                                    row["right_knee_smoothed_deg"]))
    return rows


def segment_signal(angle, fps, config=LungeConfig()):
    """Bracket each bilateral minimum by observed extension threshold crossings.

    Missing runs and clip-edge flexions are explicit review/exclusion events.
    Threshold crossings, rather than the next descent, close the final full rep.
    """
    angle = np.asarray(angle, dtype=float)
    if angle.ndim != 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("One-dimensional signal and positive FPS required")
    bottoms, boundaries, exclusions = [], [], []
    gaps = [dict(start_frame=int(a), end_frame=int(b), reason="bilateral signal unavailable")
            for a, b in finite_runs(~np.isfinite(angle))]
    for a, b in finite_runs(np.isfinite(angle)):
        values = angle[a:b]
        peaks, props = find_peaks(-values, distance=max(1, round(config.min_rep_s*fps)),
                                  prominence=config.prominence_deg)
        # Include edge flexions for review; never label them complete.
        candidates = {int(a+p): float(prom) for p, prom in zip(peaks, props["prominences"])}
        if values[0] < config.bottom_max_deg:
            candidates.setdefault(int(a), None)
        if values[-1] < config.bottom_max_deg:
            candidates.setdefault(int(b-1), None)
        for bottom, prominence in sorted(candidates.items()):
            candidate_id = len(bottoms)+1
            bottoms.append(dict(candidate_id=candidate_id, bottom_frame=bottom,
                                bottom_s=bottom/fps, bilateral_knee_deg=float(angle[bottom]),
                                prominence_deg=prominence))
            before = np.flatnonzero(angle[a:bottom] >= config.standing_deg)
            after = np.flatnonzero(angle[bottom+1:b] >= config.standing_deg)
            reason = None
            if not len(before) or not len(after):
                reason = "incomplete cycle: extension missing at clip edge or pose gap"
            else:
                start = int(a+before[-1])
                extension = int(bottom+1+after[0])
                end = extension+1  # include the extension observation in [start,end)
                duration = (end-start)/fps
                rom = min(angle[start], angle[extension])-angle[bottom]
                deep_minima = [f for f in candidates if start < f < extension and
                               candidates[f] is not None and angle[f] <= config.bottom_max_deg]
                if len(deep_minima) > 1:
                    reason = "multiple minima without a separate extension transition"
                elif angle[bottom] > config.bottom_max_deg or rom < config.min_rom_deg:
                    reason = "insufficient bilateral flexion or ROM"
                elif not config.min_cycle_s <= duration <= config.max_cycle_s:
                    reason = "implausible cycle duration"
                elif boundaries and start < boundaries[-1]["end_frame"]:
                    reason = "multiple minima without a separate extension transition"
            if reason:
                exclusions.append(dict(candidate_id=candidate_id, bottom_frame=bottom, reason=reason))
            else:
                boundaries.append(dict(rep_id=len(boundaries)+1, candidate_id=candidate_id,
                    start_frame=start, bottom_frame=bottom, extension_frame=extension,
                    end_frame=end, complete=1))
    return dict(bottoms=bottoms, boundaries=boundaries, exclusions=exclusions, unavailable_intervals=gaps)


def summarize_features(pose, frames, extras, boundaries, config=LungeConfig()):
    rows = []
    fps = pose.metadata["fps"]
    radius = max(5, round(config.smooth_s*fps))
    radius += 1-radius % 2
    radius //= 2
    for rep in boundaries:
        start, bottom, extension, end = (rep[k] for k in (
            "start_frame", "bottom_frame", "extension_frame", "end_frame"))
        row = {k: frames[0][k] for k in IDENTITY}
        row.update({k: rep[k] for k in ("rep_id", "start_frame", "bottom_frame", "extension_frame", "end_frame")})
        row.update(descent_s=(bottom-start)/fps, ascent_s=(extension-bottom)/fps,
                   leading_leg="unknown", leading_leg_source="insufficient_2d_evidence")
        hips = []
        for side, offset in zip(SIDES, (0, 1)):
            raw = np.array([r[f"{side}_knee_observed_deg"] for r in extras[start:end]])
            lean = np.array([r[f"{side}_torso_lean_deg"] for r in extras[start:end]])
            good, good_lean = raw[np.isfinite(raw)], lean[np.isfinite(lean)]
            row.update({f"{side}_min_knee_deg": float(good.min()) if len(good) else math.nan,
                        f"{side}_knee_rom_deg": float(np.ptp(good)) if len(good)>1 else math.nan,
                        f"{side}_knee_valid_fraction": float(np.isfinite(raw).mean()),
                        f"{side}_max_torso_lean_deg": float(good_lean.max()) if len(good_lean) else math.nan})
            hip = frames[bottom][f"{side}_hip_deg"]
            hips.append(hip if in_image(pose.landmarks[bottom],
                (11+offset, 23+offset, 25+offset), config.min_visibility) else math.nan)
        # A flexed front hip is a proxy, not a forced alternating-leg assignment.
        if np.isfinite(hips).all() and abs(hips[0]-hips[1]) >= config.leading_hip_difference_deg:
            row.update(leading_leg=SIDES[int(np.argmin(hips))], leading_leg_source="hip_flexion_2d_proxy")
        interpolated = any(extras[j][f"{s}_knee_interpolated"] for s in SIDES
            for f in (start, bottom, extension)
            for j in range(max(0,f-radius), min(len(extras),f+radius+1)))
        low = min(row[f"{s}_knee_valid_fraction"] for s in SIDES) < config.min_good_fraction
        row.update(events_interpolated=int(interpolated), feature_reliability=("LOW_VISIBILITY" if low else
            "REVIEW_INTERPOLATED_EVENTS" if interpolated else "OK"))
        rows.append(row)
    return rows


def validate_extras(rows, kind):
    if kind not in {"frames", "repetitions"}:
        raise ValueError("Unknown lunge supplement kind")
    fields = FRAME_FIELDS if kind == "frames" else REP_FIELDS
    identity, ids, previous_time, previous_end = None, set(), -1., 0
    for i, row in enumerate(rows):
        if set(row) != set(fields):
            raise ValueError("Lunge supplement schema mismatch")
        current = tuple(row[k] for k in IDENTITY)
        if row["exercise"] != NAME or row["schema_version"] != "1.0" or not row["run_id"] or not row["video_id"]:
            raise ValueError("Invalid lunge supplement identity")
        if identity is not None and current != identity:
            raise ValueError("Mixed lunge supplement identities")
        identity = current
        if kind == "frames":
            if integer(row["frame_index"], "frame_index") != i:
                raise ValueError("Nonconsecutive lunge frames")
            timestamp = number(row["timestamp_s"], "timestamp_s")
            if timestamp < 0 or timestamp <= previous_time:
                raise ValueError("Invalid lunge timestamp")
            previous_time = timestamp
        else:
            rep_id = integer(row["rep_id"], "rep_id")
            if rep_id < 1 or rep_id in ids:
                raise ValueError("Invalid lunge rep ID")
            ids.add(rep_id)
            start, bottom, extension, end = [integer(row[k], k) for k in (
                "start_frame", "bottom_frame", "extension_frame", "end_frame")]
            if not previous_end <= start < bottom < extension < end:
                raise ValueError("Invalid lunge event order")
            previous_end = end
            for name in ("descent_s", "ascent_s"):
                if number(row[name], name) <= 0:
                    raise ValueError("Invalid lunge phase duration")
            if row["leading_leg"] not in {*SIDES, "unknown"} or row["leading_leg_source"] != (
                "insufficient_2d_evidence" if row["leading_leg"] == "unknown" else "hip_flexion_2d_proxy"):
                raise ValueError("Invalid leading-leg evidence")
            if row["feature_reliability"] not in {"OK", "LOW_VISIBILITY", "REVIEW_INTERPOLATED_EVENTS"}:
                raise ValueError("Invalid lunge reliability")
        for name in fields:
            if name.endswith("interpolated"):
                boolean(row[name], name)
            elif name.endswith("_deg") or name.endswith("_fraction"):
                value = number(row[name], name, optional=not name.endswith("fraction"))
                limit = 1 if name.endswith("fraction") else 90 if "torso_lean" in name else 180
                if value is not None and not 0 <= value <= limit:
                    raise ValueError("Lunge measurement out of bounds")


def analyze(pose, frames, options):
    config = LungeConfig(min_visibility=options.min_visibility, max_gap_s=options.max_gap_s,
                         smooth_s=options.smooth_s)
    extras = extract_frame_features(pose, frames, config)
    events = segment_signal([r["bilateral_knee_deg"] for r in extras], pose.metadata["fps"], config)
    reps = summarize_features(pose, frames, extras, events["boundaries"], config)
    parameters = dict(asdict(config), detector_version="bilateral_knee_v1",
        rep_definition="one descent and recovery; each leg separately, not a left-right pair",
        signal="maximum of independently processed bilateral knee angles; both required",
        validity="unverified; no knee-ground contact or sandbag observation",
        leading_leg="2D hip-flexion proxy; unknown when ambiguous")
    return ExerciseResult(events["boundaries"], events, [
        Supplement("sandbag_lunge_frames.csv", "frames", FRAME_FIELDS, extras,
                   lambda rows: validate_extras(rows, "frames")),
        Supplement("sandbag_lunge_repetitions.csv", "repetitions", REP_FIELDS, reps,
                   lambda rows: validate_extras(rows, "repetitions")),
    ], parameters)
