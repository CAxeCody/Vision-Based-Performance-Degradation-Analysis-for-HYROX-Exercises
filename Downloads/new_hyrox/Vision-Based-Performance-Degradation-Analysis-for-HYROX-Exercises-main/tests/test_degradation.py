"""Trend/length logic and end-to-end checks. Synthetic clips: behavior, not real-athlete accuracy."""
from pathlib import Path
import json
import math
import subprocess
import sys
import numpy as np
import pytest
from hyrox.degradation import (TrendConfig, assign_lengths, degradation_summary, feature_trend,
                               load_repetitions)
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.synthetic import FPS, build_pose, phase, truth_peak_frames

ROOT = Path(__file__).resolve().parents[1]


def cycles(result):
    return next(t for t in result.exercise_result.supplements if t.filename.endswith("repetitions.csv")).rows


def test_synthetic_truth_peaks_match_cadence():
    peaks = truth_peak_frames(phase(10, 1.0))               # 2 steps/s for 10 s
    assert len(peaks) == 20 and set(np.diff(peaks)) <= {14, 15, 16}


def test_assign_lengths_requires_persistent_flip_and_marks_turns():
    ltr, rtl = "left_to_right", "right_to_left"
    steady = [ltr] * 10 + [rtl] * 10
    length, reason, flips = assign_lengths(steady, TrendConfig(), stationary_is_transition=True)
    assert flips == [10] and length[9] == 1 and length[10] == 2
    assert [i for i, r in enumerate(reason) if r == "near_turn"] == [8, 9, 10, 11]
    noisy = [ltr] * 10 + [rtl] + [ltr] * 10                 # one stray label is not a turn
    assert assign_lengths(noisy, TrendConfig(), True)[2] == []
    still = [ltr] * 3 + ["stationary"] * 2 + [ltr] * 3
    assert [r for r in assign_lengths(still, TrendConfig(), True)[1]].count("not_moving") == 2
    assert all(r is None for r in assign_lengths(still, TrendConfig(), False)[1])  # pulls may stand still


def test_feature_trend_labels():
    t = np.arange(20, dtype=float)
    rng = np.random.default_rng(0)
    assert feature_trend(t, 100 + rng.normal(0, 1, 20))["status"] == "NO_CLEAR_TREND"
    assert feature_trend(t, 100 - 1.5 * t + rng.normal(0, 1, 20))["status"] == "DECREASING"
    assert feature_trend(t, 100 + 1.5 * t + rng.normal(0, 1, 20))["status"] == "INCREASING"
    assert feature_trend(t[:5], t[:5])["status"] == "INSUFFICIENT_DATA"
    tiny = feature_trend(t, 100 + .01 * t)                   # real slope but below the 5% effect floor
    assert tiny["status"] == "NO_CLEAR_TREND"


def test_cadence_only_slowdown_is_not_read_as_stride_change():
    """Regression for the SL1 finding: peak-to-trough amplitude rises when cadence falls."""
    pose = build_pose("push", phase(20, 1.0, .75), 25, jitter_px=2, rng=np.random.default_rng(1))
    summary = degradation_summary(cycles(analyze_pose(pose, "sled_push")), "sled_push", FPS)
    assert summary["trends"]["rate_per_min"]["status"] == "DECREASING"
    assert summary["trends"]["peak_separation_torso"]["status"] == "NO_CLEAR_TREND"


def test_stride_shrink_is_detected_without_rate_change():
    amplitude = np.linspace(40, 30, int(20 * FPS))
    pose = build_pose("push", phase(20, 1.0), 25, jitter_px=2, rng=np.random.default_rng(2), amplitude_px=amplitude)
    summary = degradation_summary(cycles(analyze_pose(pose, "sled_push")), "sled_push", FPS)
    assert summary["trends"]["peak_separation_torso"]["status"] == "DECREASING"
    assert summary["trends"]["rate_per_min"]["status"] == "NO_CLEAR_TREND"


def test_pull_summary_and_turn_exclusion_option():
    pose = build_pose("pull", phase(15, .75, .6), jitter_px=1, rng=np.random.default_rng(3))
    summary = degradation_summary(cycles(analyze_pose(pose, "sled_pull")), "sled_pull", FPS)
    assert "elbow_min_deg" in summary["trends"] and summary["trends"]["rate_per_min"]["status"] == "DECREASING"
    assert summary["lengths"]["count"] == 1               # a stationary pull is one length
    turns = build_pose("push", phase(20, 1.0, turn_period_s=5.), 25, turn_period_s=5.)
    rows = cycles(analyze_pose(turns, "sled_push"))
    kept = degradation_summary(rows, "sled_push", FPS, TrendConfig(exclude_turns=False))
    dropped = degradation_summary(rows, "sled_push", FPS, TrendConfig(exclude_turns=True))
    assert kept["lengths"]["count"] >= 3 and kept["excluded_cycles"]["near_turn"] == 0   # opt-in only
    assert dropped["excluded_cycles"]["near_turn"] > 0
    assert dropped["trends"]["rate_per_min"]["n_cycles"] < kept["trends"]["rate_per_min"]["n_cycles"]


def test_low_reliability_cycles_are_excluded_and_summary_is_strict_json():
    pose = build_pose("push", phase(12, 1.0), 25)
    rows = [dict(r) for r in cycles(analyze_pose(pose, "sled_push"))]
    for r in rows[:4]:
        r["feature_reliability"] = "LOW_VISIBILITY"
    rows[5]["left_elbow_mean_deg"] = rows[5]["right_elbow_mean_deg"] = math.nan
    summary = degradation_summary(rows, "sled_push", FPS)
    assert summary["excluded_cycles"]["reliability"] == 4
    assert summary["trends"]["rate_per_min"]["n_cycles"] == len(rows) - 4
    json.dumps(summary, allow_nan=False)


def test_cli_writes_report_once_and_refuses_to_overwrite(tmp_path):
    pose = build_pose("push", phase(15, 1.0, .8), 25, jitter_px=1, rng=np.random.default_rng(4))
    run = export_analysis(analyze_pose(pose, "sled_push"), pose, tmp_path / "runs")
    csv_rows = load_repetitions(run / "sled_push_repetitions.csv")
    assert csv_rows and isinstance(csv_rows[0]["rate_per_min"], float)
    command = [sys.executable, "-B", str(ROOT / "src/run_degradation.py"), "--run-dir", str(run), "--no-plot"]
    first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    report = json.loads((run / "degradation" / "degradation_summary.json").read_text())
    assert report["trends"]["rate_per_min"]["status"] == "DECREASING"
    assert subprocess.run(command, cwd=ROOT, capture_output=True, text=True).returncode != 0
