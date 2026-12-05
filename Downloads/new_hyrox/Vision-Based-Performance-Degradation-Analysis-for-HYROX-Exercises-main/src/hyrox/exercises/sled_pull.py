"""Sled Pull baseline: one hand-over-hand exchange (peak-to-peak wrist separation).

Rope and hands can be small or occluded; wrist gaps are never filled beyond the common
short-gap limit. Works whether the athlete stands still or walks backward (see
travel_direction). No rope, sled, load or lane detection.
"""
import math
import numpy as np
from .cyclic import SIDES, _arr, analyze_cyclic

NAME = "sled_pull"
PAIR = (15, 16)  # left wrist, right wrist
DEFAULTS = dict(min_cycle_s=0.3, max_cycle_s=4.0, prominence_torso=0.2)
SPECIFIC_FIELDS = tuple(f"{s}_{n}" for s in SIDES for n in (
    "elbow_min_deg", "elbow_rom_deg", "elbow_valid_fraction",
    "hip_min_deg", "knee_mean_deg")) + ("larger_elbow_rom_side",)
STRINGS = {"larger_elbow_rom_side": {"left", "right", "unknown"}}
REQUIRED = {f"{s}_elbow_valid_fraction" for s in SIDES}


def pull_features(extras, rep, direction, ctx):
    config = ctx["config"]
    window = extras[rep["start_frame"]:rep["end_frame"]]
    out = {}
    for side in SIDES:
        elbow, hip, knee = (_arr(window, f"{side}_{j}_deg") for j in ("elbow", "hip", "knee"))
        good_elbow = elbow[np.isfinite(elbow)]
        good_hip, good_knee = hip[np.isfinite(hip)], knee[np.isfinite(knee)]
        out.update({f"{side}_elbow_min_deg": float(good_elbow.min()) if len(good_elbow) else math.nan,
                    f"{side}_elbow_rom_deg": float(np.ptp(good_elbow)) if len(good_elbow) > 1 else math.nan,
                    f"{side}_elbow_valid_fraction": float(np.isfinite(elbow).mean()),
                    f"{side}_hip_min_deg": float(good_hip.min()) if len(good_hip) else math.nan,
                    f"{side}_knee_mean_deg": float(good_knee.mean()) if len(good_knee) else math.nan})
    roms = [out[f"{s}_elbow_rom_deg"] for s in SIDES]
    # Descriptive only: which elbow moved more this cycle (not a claim about which arm "pulled").
    out["larger_elbow_rom_side"] = ("unknown" if not np.isfinite(roms).all() or
        abs(roms[0] - roms[1]) < config.elbow_rom_difference_deg else SIDES[int(np.argmax(roms))])
    return out


def analyze(pose, frames, options):
    return analyze_cyclic(NAME, PAIR, pose, frames, options, pull_features, SPECIFIC_FIELDS,
        STRINGS, REQUIRED, DEFAULTS, dict(
            rep_definition="one hand-over-hand exchange: peak to peak of normalized wrist separation",
            signal="|left wrist x - right wrist x| / video-median torso length",
            validity="unverified; no rope, sled, load or lane observation",
            larger_elbow_rom_side="descriptive: elbow with larger observed ROM; unknown when similar"))
