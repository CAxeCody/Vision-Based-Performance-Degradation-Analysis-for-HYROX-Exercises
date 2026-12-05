"""Trend analysis across sled cycles: length (turn) segmentation plus robust per-feature trends.

Input is the per-cycle table a sled module writes. Output describes how image-space motion
features change over the clip. It does NOT measure fatigue: there is no fatigue ground truth,
every cycle stays `unverified`, and a trend can have causes other than tiring (camera angle,
sled load changes, turns, pacing). Each trend is labeled with how much evidence supports it.
"""
from dataclasses import dataclass, asdict
import csv
import math
import numpy as np
from scipy.stats import theilslopes

MOVING = {"left_to_right", "right_to_left"}
STRING_COLUMNS = {"schema_version", "run_id", "video_id", "exercise", "travel_direction",
                  "feature_reliability", "lead_leg", "lead_leg_source",
                  "larger_elbow_rom_side", "validity"}
# Per-exercise feature -> how to build it from a cycle row.
FEATURES = {
    "sled_push": {"rate_per_min": ("rate_per_min",),
                  "peak_separation_torso": ("peak_separation_torso",),
                  "mean_torso_lean_deg": ("mean_torso_lean_deg",),
                  "elbow_mean_deg": ("left_elbow_mean_deg", "right_elbow_mean_deg")},
    "sled_pull": {"rate_per_min": ("rate_per_min",),
                  "peak_separation_torso": ("peak_separation_torso",),
                  "mean_torso_lean_deg": ("mean_torso_lean_deg",),
                  "elbow_min_deg": ("left_elbow_min_deg", "right_elbow_min_deg")},
}
# A stationary push cycle is suspicious (turning, stalled sled); for a pull it is normal.
STATIONARY_IS_TRANSITION = {"sled_push": True, "sled_pull": False}


@dataclass(frozen=True)
class TrendConfig:
    min_cycles: int = 8              # fewer usable cycles -> INSUFFICIENT_DATA
    confidence: float = 0.95         # Theil-Sen slope interval
    min_relative_change: float = 0.05  # |slope x duration| / |median| needed to call a trend
    turn_margin_cycles: int = 2      # cycles flagged on each side of a confirmed direction flip
    min_length_cycles: int = 3       # a new direction must persist this many moving cycles
    exclude_turns: bool = False      # opt-in: SL3 found it cost data without reducing false trends
    edge_fraction: float = 1 / 3     # early/late windows for the descriptive comparison

    def __post_init__(self):
        if any(not math.isfinite(v) for v in asdict(self).values() if not isinstance(v, bool)):
            raise ValueError("Trend parameters must be finite")
        if self.min_cycles < 3 or self.min_length_cycles < 1 or self.turn_margin_cycles < 0:
            raise ValueError("Invalid trend cycle counts")
        if not 0.5 < self.confidence < 1 or self.min_relative_change < 0 or not 0 < self.edge_fraction <= .5:
            raise ValueError("Invalid trend thresholds")


def load_repetitions(path):
    """Read a *_repetitions.csv written by the pipeline; empty cells become NaN."""
    rows = []
    with open(path, newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            rows.append({k: (v if k in STRING_COLUMNS else (math.nan if v == "" else float(v)))
                         for k, v in raw.items()})
    return rows


def assign_lengths(directions, config=TrendConfig(), stationary_is_transition=True):
    """Split cycles into lengths at confirmed direction flips.

    A flip needs `min_length_cycles` consecutive moving cycles in the new direction, so a single
    noisy direction label does not create a turn. Cycles near a flip, and (for pushes) cycles that
    are not moving, are marked as transitions. Returns (length_id, transition_reason, flip_indices).
    """
    n = len(directions)
    moving = [i for i, d in enumerate(directions) if d in MOVING]
    flips, current = [], None
    for k, i in enumerate(moving):
        if current is None:
            current = directions[i]
        elif directions[i] != current:
            ahead = moving[k:k + config.min_length_cycles]
            if len(ahead) == config.min_length_cycles and all(directions[j] == directions[i] for j in ahead):
                flips.append(i)
                current = directions[i]
    length_id = [1 + sum(i >= f for f in flips) for i in range(n)]
    reason = [None] * n
    if stationary_is_transition:
        for i, d in enumerate(directions):
            if d not in MOVING:
                reason[i] = "not_moving"
    for f in flips:
        for j in range(max(0, f - config.turn_margin_cycles), min(n, f + config.turn_margin_cycles)):
            reason[j] = "near_turn"
    return length_id, reason, flips


def _feature_value(row, columns):
    values = [row[c] for c in columns if c in row and math.isfinite(row[c])]
    return float(np.mean(values)) if values else math.nan


def _finite_or_none(value):
    return value if math.isfinite(value) else None


def feature_trend(t_s, y, config=TrendConfig()):
    t_s, y = np.asarray(t_s, float), np.asarray(y, float)
    n = len(y)
    out = dict(n_cycles=n, status="INSUFFICIENT_DATA", slope_per_min=None, slope_low_per_min=None,
               slope_high_per_min=None, intercept=None, relative_change_over_clip=None,
               early_mean=None, late_mean=None, early_to_late_pct=None)
    if n < config.min_cycles or np.ptp(t_s) <= 0:
        return out
    slope, intercept, low, high = theilslopes(y, t_s, alpha=config.confidence)
    median = float(np.median(y))
    relative = slope * np.ptp(t_s) / abs(median) if median else math.nan
    k = max(1, int(n * config.edge_fraction))
    early, late = float(y[:k].mean()), float(y[-k:].mean())
    status = "NO_CLEAR_TREND"
    if math.isfinite(relative) and abs(relative) >= config.min_relative_change:
        status = "INCREASING" if low > 0 else "DECREASING" if high < 0 else status
    out.update(status=status, slope_per_min=float(slope * 60), slope_low_per_min=float(low * 60),
               slope_high_per_min=float(high * 60), intercept=float(intercept),
               relative_change_over_clip=float(relative) if math.isfinite(relative) else None,
               early_mean=early, late_mean=late,
               early_to_late_pct=float((late - early) / abs(early) * 100) if early else None)
    return out


def degradation_summary(rows, exercise, fps, config=TrendConfig()):
    """Trend report for one run. `rows` are cycle dictionaries (see load_repetitions)."""
    if exercise not in FEATURES:
        raise ValueError(f"No trend features defined for {exercise}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Positive FPS required")
    directions = [r["travel_direction"] for r in rows]
    length_id, transition, flips = assign_lengths(directions, config, STATIONARY_IS_TRANSITION[exercise])
    cycles, exclusions = [], dict(reliability=0, not_moving=0, near_turn=0)
    for r, lid, why in zip(rows, length_id, transition):
        reason = None
        if r["feature_reliability"] != "OK":
            reason = "reliability"
        elif config.exclude_turns and why:
            reason = why
        cycles.append(dict(rep_id=int(r["rep_id"]), start_s=r["start_frame"] / fps, length_id=lid,
                           transition=why, reliability=r["feature_reliability"], excluded_for=reason,
                           values={f: _finite_or_none(_feature_value(r, cols))
                                   for f, cols in FEATURES[exercise].items()}))
    trends = {}
    for feature in FEATURES[exercise]:
        keep = [c for c in cycles if c["excluded_for"] is None and c["values"][feature] is not None]
        trends[feature] = feature_trend([c["start_s"] for c in keep], [c["values"][feature] for c in keep], config)
    for c in cycles:
        if c["excluded_for"]:
            exclusions[c["excluded_for"]] += 1
    starts = [c["start_s"] for c in cycles]
    return dict(exercise=exercise, fps=fps, n_cycles=len(cycles), config=asdict(config),
                lengths=dict(count=1 + len(flips),
                             turn_times_s=[rows[f]["start_frame"] / fps for f in flips]),
                excluded_cycles=exclusions, trends=trends, cycles=cycles,
                clip_span_s=(max(starts) - min(starts)) if starts else 0.0,
                interpretation=("Trends describe image-space motion changes across cycles. They are not "
                                "a fatigue measurement; cycles remain unverified and no fatigue labels exist."))
