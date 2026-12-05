"""Sled Push baseline: one step (peak-to-peak ankle separation) is one cycle.

Best with a side or three-quarter view. The sled can hide the lower legs; ankle gaps
are never filled beyond the common short-gap limit. No sled, load or lane detection.
"""
import math
import numpy as np
from ..contracts import ExerciseResult
from .cyclic import SIDES, _arr, _in, analyze_cyclic

NAME = "sled_push"
PAIR = (27, 28)  # left ankle, right ankle
DEFAULTS = dict(min_cycle_s=0.25, max_cycle_s=3.0, prominence_torso=0.15)
SPECIFIC_FIELDS = tuple(f"{s}_{n}" for s in SIDES for n in (
    "knee_min_deg", "knee_rom_deg", "knee_valid_fraction",
    "elbow_mean_deg", "elbow_valid_fraction")) + ("lead_leg", "lead_leg_source")
STRINGS = {"lead_leg": {"left", "right", "unknown"},
           "lead_leg_source": {"ankle_position_2d_proxy", "insufficient_2d_evidence"}}
REQUIRED = {f"{s}_{n}_valid_fraction" for s in SIDES for n in ("knee", "elbow")}


def push_features(extras, rep, direction, ctx):
    pose, config = ctx["pose"], ctx["config"]
    start, end = rep["start_frame"], rep["end_frame"]
    window = extras[start:end]
    out = {}
    for side in SIDES:
        knee, elbow = _arr(window, f"{side}_knee_deg"), _arr(window, f"{side}_elbow_deg")
        good_knee, good_elbow = knee[np.isfinite(knee)], elbow[np.isfinite(elbow)]
        out.update({f"{side}_knee_min_deg": float(good_knee.min()) if len(good_knee) else math.nan,
                    f"{side}_knee_rom_deg": float(np.ptp(good_knee)) if len(good_knee) > 1 else math.nan,
                    f"{side}_knee_valid_fraction": float(np.isfinite(knee).mean()),
                    f"{side}_elbow_mean_deg": float(good_elbow.mean()) if len(good_elbow) else math.nan,
                    f"{side}_elbow_valid_fraction": float(np.isfinite(elbow).mean())})
    # At peak separation the foot furthest along the travel direction is the leading foot.
    # Left/right labels can swap in side view, so this stays an explicit 2D proxy.
    out.update(lead_leg="unknown", lead_leg_source="insufficient_2d_evidence")
    if (direction in {"left_to_right", "right_to_left"} and pose.detected[start]
            and _in(pose.landmarks[start], PAIR, config)):
        left_x, right_x = pose.landmarks[start, PAIR[0], 0], pose.landmarks[start, PAIR[1], 0]
        if left_x != right_x:
            ahead_is_larger_x = direction == "left_to_right"
            lead = SIDES[0] if (left_x > right_x) == ahead_is_larger_x else SIDES[1]
            out.update(lead_leg=lead, lead_leg_source="ankle_position_2d_proxy")
    return out


def analyze(pose, frames, options):
    return analyze_cyclic(NAME, PAIR, pose, frames, options, push_features, SPECIFIC_FIELDS,
        STRINGS, REQUIRED, DEFAULTS, dict(
            rep_definition="one step: peak to peak of normalized ankle horizontal separation",
            signal="|left ankle x - right ankle x| / video-median torso length",
            validity="unverified; no sled, load, lane or turn observation",
            lead_leg="2D ankle-position proxy; unknown when direction or ankles are unclear"))
