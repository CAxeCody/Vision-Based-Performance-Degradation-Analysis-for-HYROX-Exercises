"""Wall Ball temporal proxies; no quality score, new segmentation or validity rule."""
from dataclasses import dataclass, asdict
import math
import numpy as np

from ..signals import finite_runs, smooth_finite_runs
from . import VERSION
from .sources import SOURCES


@dataclass(frozen=True)
class Config:
    min_visibility: float = .7
    min_coverage: float = .8
    smooth_s: float = .17
    post_extension_s: float = .30
    min_angle_range_deg: float = 5.
    min_wrist_range_torso: float = .10
    peak_band_fraction: float = .90
    max_peak_band_s: float = .20

    def __post_init__(self):
        if any(not math.isfinite(x) or x <= 0 for x in asdict(self).values()):
            raise ValueError("Configuration values must be positive and finite")
        if any(x > 1 for x in (self.min_visibility, self.min_coverage, self.peak_band_fraction)):
            raise ValueError("Invalid fraction")


def value(row, key):
    x = row[key]
    return float(x) if x not in (None, "") else math.nan


def signals_for_side(run, side, config):
    arrays = {k: [] for k in ("knee", "hip", "wrist")}
    joints = {"knee": ("hip", "knee", "ankle"), "hip": ("shoulder", "hip", "knee"),
              "wrist": ("shoulder", "hip", "wrist")}
    for row, extra in zip(run["frames"], run["extras"]):
        for name in arrays:
            vis = [value(extra, f"{side}_{j}_visibility") for j in joints[name]]
            observed = int(row["pose_detected"]) and all(np.isfinite(v) and v >= config.min_visibility for v in vis)
            x = value(extra, f"{side}_wrist_height_torso") if name == "wrist" else value(row, f"{side}_{name}_deg")
            arrays[name].append(x if observed else math.nan)
    return {k: np.array(v) for k, v in arrays.items()}


def velocity(values, fps, smooth_s):
    """Differentiate finite raw runs, with no filling or cross-gap smoothing.

    Remove each run's smoothing/gradient edge support. This is deliberately
    conservative: a high-visibility wrong-person pose still requires review.
    """
    values = np.asarray(values, float)
    result = np.full(len(values), np.nan)
    smoothed = smooth_finite_runs(values, fps, smooth_s)
    window = max(5, round(smooth_s*fps))
    window += 1-window % 2
    margin = window//2+1
    for start, end in finite_runs(np.isfinite(values)):
        if end-start > 2*margin+2:
            deriv = np.gradient(smoothed[start:end], 1/fps)
            result[start+margin:end-margin] = deriv[margin:-margin]
    return result


def peak_event(values, derivative, start, end, fps, min_range, config):
    raw = np.asarray(values[start:end])
    speed = np.asarray(derivative[start:end])
    coverage = float(np.isfinite(raw).mean()) if len(raw) else 0.
    result = dict(status="unavailable", frame=None, timestamp_s=None, coverage=coverage,
                  derivative_coverage=float(np.isfinite(speed).mean()) if len(speed) else 0.,
                  band_start_frame=None, band_end_frame=None, reason="insufficient_observations")
    if coverage < config.min_coverage or result["derivative_coverage"] < config.min_coverage:
        return result
    if np.ptp(raw[np.isfinite(raw)]) < min_range:
        return dict(result, reason="insufficient_motion_range")
    maximum = float(np.nanmax(speed))
    if maximum <= 0:
        return dict(result, reason="no_positive_peak")
    bands = list(finite_runs(np.isfinite(speed) & (speed >= maximum*config.peak_band_fraction)))
    if len(bands) != 1:
        return dict(result, reason="multiple_peak_bands")
    left, right = bands[0]
    if left == 0 or right == len(speed) or not np.isfinite(speed[left-1]) or not np.isfinite(speed[right]):
        return dict(result, reason="peak_at_search_or_missing_boundary")
    if (right-left)/fps > config.max_peak_band_s:
        return dict(result, reason="broad_peak")
    frame = start+(left+right-1)//2
    return dict(result, status="measured_proxy", frame=int(frame), timestamp_s=frame/fps,
                band_start_frame=int(start+left), band_end_frame=int(start+right), reason="finite_unique_peak_band")


def summarize(rows):
    """Within-video descriptors only; first reps are a reference, not expert GT."""
    output = {}
    for key in ("duration_s", "ascent_fraction", "wrist_minus_knee_peak_s", "wrist_minus_hip_peak_s"):
        good = [r for r in rows if r["timing_eligible"] and r[key] is not None]
        values = np.array([r[key] for r in good], float)
        item = dict(n=len(good), median=None, iqr=None, slope_per_rep=None,
                    first3_median=None, last3_median=None, last_minus_first=None,
                    relative_change_percent=None, reference_rep_ids=[], comparison_rep_ids=[])
        if len(values):
            item.update(median=float(np.median(values)), iqr=float(np.diff(np.quantile(values, [.25,.75]))[0]))
        if len(values) >= 6:
            first, last = float(np.median(values[:3])), float(np.median(values[-3:]))
            item.update(first3_median=first, last3_median=last, last_minus_first=last-first,
                        reference_rep_ids=[r["rep_id"] for r in good[:3]], comparison_rep_ids=[r["rep_id"] for r in good[-3:]],
                        slope_per_rep=float(np.polyfit([r["rep_id"] for r in good], values, 1)[0]))
            # Ratios of signed lags near zero are misleading; only positive durations.
            if key == "duration_s" and first > 0:
                item["relative_change_percent"] = 100*(last-first)/first
        output[key] = item
    return output


def build_evidence(run, *, view_reviewed=False, exclusions=None, config=Config()):
    exclusions = dict(exclusions or {})
    ids = {int(r["rep_id"]) for r in run["reps"]}
    if set(exclusions)-ids or any(not isinstance(v, str) or not v.strip() for v in exclusions.values()):
        raise ValueError("Exclusions require existing Rep IDs and reasons")
    fps = run["fps"]
    side = run["frames"][0]["selected_side"]
    raw = signals_for_side(run, side, config)
    rows, curves = [], []
    for rep in run["reps"]:
        rid = int(rep["rep_id"])
        sub = run["rep_extras"][rid]
        start, end = int(rep["start_frame"]), int(rep["end_frame"])
        bottom, extension = int(sub["bottom_frame"]), int(sub["extension_frame"])
        search_end = min(end, extension+round(config.post_extension_s*fps)+1)
        blocked = []
        if not view_reviewed: blocked.append("view_or_identity_not_reviewed")
        if rid in exclusions: blocked.append("explicit_pose_exclusion")
        if int(rep["complete"]) != 1: blocked.append("incomplete_rep")
        if int(sub["events_interpolated"]): blocked.append("source_event_uses_interpolated_support")
        if np.isfinite(raw["knee"][start:end]).mean() < config.min_coverage:
            blocked.append("low_knee_coverage")
        events = {}
        derivatives = {}
        for name in raw:
            # Rep-local derivative prevents neighboring/excluded reps influencing peaks.
            local = velocity(raw[name][start:end], fps, config.smooth_s)
            derivative = np.full(len(raw[name]), np.nan)
            derivative[start:end] = local
            derivatives[name] = derivative
            event = peak_event(raw[name], derivative, bottom, search_end, fps,
                               config.min_wrist_range_torso if name == "wrist" else config.min_angle_range_deg, config)
            if blocked:
                event.update(status="unavailable", frame=None, timestamp_s=None,
                             band_start_frame=None, band_end_frame=None, reason=";".join(blocked))
            events[name] = event
        row = dict(rep_id=rid, start_frame=start, end_frame=end, bottom_frame=bottom,
                   extension_frame=extension, start_s=start/fps, end_s=end/fps,
                   evidence_timestamp_s=bottom/fps, selected_side=side,
                   duration_s=(end-start)/fps, descent_s=(bottom-start)/fps,
                   ascent_s=(extension-bottom)/fps, post_extension_s=(end-extension)/fps,
                   ascent_fraction=(extension-bottom)/(end-start),
                   timing_eligible=not blocked, blocked_reasons=blocked,
                   exclusion_reason=exclusions.get(rid), events=events,
                   wrist_minus_knee_peak_s=None, wrist_minus_hip_peak_s=None,
                   timing_quantization_s=1/fps, phase_search_start=bottom, phase_search_end=search_end,
                   catch_status="not_measured", release_status="not_measured", quality_status="not_scored")
        for joint in ("knee", "hip"):
            if all(events[n]["status"] == "measured_proxy" for n in (joint, "wrist")):
                row[f"wrist_minus_{joint}_peak_s"] = (events["wrist"]["frame"]-events[joint]["frame"])/fps
        rows.append(row)
        for frame in range(start, end):
            record = dict(rep_id=rid, frame_index=frame, timestamp_s=frame/fps)
            for name in raw:
                for suffix, x in (("raw", raw[name][frame]), ("velocity", derivatives[name][frame])):
                    record[f"{name}_{suffix}"] = float(x) if np.isfinite(x) else None
            curves.append(record)
    evidence = dict(version=VERSION, exercise="wall_ball", video_id=run["manifest"]["video_id"],
                    run_id=run["manifest"]["run_id"], fps=fps, view_reviewed=bool(view_reviewed),
                    input_sha256=run["hashes"], config=asdict(config), repetitions=rows,
                    trends=summarize(rows), sources=SOURCES,
                    status="experimental_descriptive_evidence_not_validated_aqa",
                    limitations=["2D viewpoint-dependent proxies, not force, effort, fatigue or true 3D angles",
                                 "Wrist relative-height speed is not elbow extension, ball release or catch",
                                 "Event detectors and thresholds have not been validated against human timing labels",
                                 "Manual view review does not guarantee identity; high-confidence wrong-person poses can survive",
                                 "No quality labels, quality score, performance degradation score or LLM evaluation results"])
    return evidence, curves


def template_feedback(evidence):
    records = []
    for row in evidence["repetitions"]:
        lag = row["wrist_minus_knee_peak_s"]
        if not row["timing_eligible"] or lag is None:
            text = f"Rep {row['rep_id']}: timing relation unavailable. Review visibility, view and event reliability; do not infer coordination."
            status = "abstain"
        else:
            text = (f"Rep {row['rep_id']}: wrist-relative-height speed peaks {abs(lag):.3f} s "
                    f"{'after' if lag >= 0 else 'before'} knee extension speed. "
                    "Review this transition in the video; this timing difference alone does not establish a technique error.")
            status = "observation_only"
        records.append(dict(rep_id=row["rep_id"], timestamp_s=row["evidence_timestamp_s"],
                            method="deterministic_template", status=status, text=text,
                            source_ids=["CF_WALL_BALL"], quality_score=None))
    return records
