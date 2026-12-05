"""Sled push/pull behavior tests. Synthetic geometry establishes behavior, not real-video accuracy."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pytest
from hyrox.exercises import get_exercise
from hyrox.exercises.cyclic import CycleConfig, segment_cycles
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.synthetic import build_pose, phase
from hyrox.schemas import EXERCISES

FPS = 30.


def reps(result):
    return next(t for t in result.exercise_result.supplements if t.filename.endswith("repetitions.csv")).rows


def test_registry_and_schema_know_both_sleds():
    for name in ("sled_push", "sled_pull"):
        assert name in EXERCISES
        assert get_exercise(name).NAME == name


def test_segment_cycles_basics():
    t = np.arange(300) / FPS
    steady = np.abs(np.sin(2 * np.pi * 1.0 * t))          # one peak every 0.5 s
    events = segment_cycles(steady, FPS)
    assert len(events["boundaries"]) == 19
    assert not segment_cycles(np.full(300, .4), FPS)["boundaries"]
    for a, b in zip(events["boundaries"], events["boundaries"][1:]):
        assert a["start_frame"] < a["trough_frame"] < a["end_frame"] <= b["start_frame"]
    slow = segment_cycles(np.abs(np.sin(2 * np.pi * .2 * t)), FPS, CycleConfig(max_cycle_s=2.))
    assert not slow["boundaries"] and slow["exclusions"][0]["reason"] == "implausible cycle duration"


def test_gap_splits_cycles_instead_of_bridging():
    t = np.arange(300) / FPS
    signal = np.abs(np.sin(2 * np.pi * 1.0 * t))
    signal[100:130] = np.nan
    events = segment_cycles(signal, FPS)
    assert events["unavailable_intervals"][0]["start_frame"] == 100
    assert all(not (b["start_frame"] < 130 and b["end_frame"] > 100) for b in events["boundaries"])


def test_push_pipeline_counts_steps_and_reports_direction(tmp_path):
    pose = build_pose("push", phase(10, 1.0), speed_px_s=40)   # 2 steps/s, moving right
    before = pose.landmarks.copy()
    result = analyze_pose(pose, "sled_push")
    np.testing.assert_equal(pose.landmarks, before)
    rows = reps(result)
    assert len(rows) == 19
    assert all(abs(r["duration_s"] - 0.5) < 0.07 for r in rows)
    assert all(abs(r["rate_per_min"] - 120) < 18 for r in rows)
    assert {r["travel_direction"] for r in rows} == {"left_to_right"}
    assert all(abs(r["hip_speed_torso_per_s"] - .4) < .1 for r in rows)
    assert all(abs(r["mean_torso_lean_deg"] - 30) < 1 for r in rows)
    assert all(r["lead_leg_source"] == "ankle_position_2d_proxy" for r in rows)
    assert {r["validity"] for r in result.repetitions} == {"unverified"}
    output = export_analysis(result, pose, tmp_path)
    assert (output / "sled_push_frames.csv").is_file() and (output / "sled_push_repetitions.csv").is_file()
    assert json.loads((output / "manifest.json").read_text())["exercise"] == "sled_push"


def test_mirrored_video_flips_direction_but_lead_leg_labels_follow_body():
    forward = reps(analyze_pose(build_pose("push", phase(6, 1.0), 40), "sled_push"))
    mirrored = reps(analyze_pose(build_pose("push", phase(6, 1.0), 40, mirror=True), "sled_push"))
    assert {r["travel_direction"] for r in mirrored} == {"right_to_left"}
    assert [r["lead_leg"] for r in forward] == [r["lead_leg"] for r in mirrored]  # labels follow the body


def test_push_slowdown_is_visible_in_cycle_features():
    rows = reps(analyze_pose(build_pose("push", phase(15, 1.0, .75), 25), "sled_push"))
    third = len(rows) // 3
    early, late = rows[:third], rows[-third:]
    assert np.mean([r["duration_s"] for r in late]) > np.mean([r["duration_s"] for r in early]) + .1
    assert np.polyfit(range(len(rows)), [r["rate_per_min"] for r in rows], 1)[0] < 0


def test_pose_dropout_never_creates_cycle_across_gap():
    pose = build_pose("push", phase(8, 1.0), 40, drop=set(range(100, 130)))
    result = analyze_pose(pose, "sled_push")
    for r in result.repetitions:
        assert r["end_frame"] <= 100 or r["start_frame"] >= 130
    assert result.exercise_result.events["unavailable_intervals"]


def test_pull_pipeline_stationary_hand_over_hand(tmp_path):
    pose = build_pose("pull", phase(10, .75))                  # 1.5 exchanges/s, athlete stays put
    result = analyze_pose(pose, "sled_pull")
    rows = reps(result)
    assert 13 <= len(rows) <= 14
    assert all(abs(r["rate_per_min"] - 90) < 14 for r in rows)
    assert {r["travel_direction"] for r in rows} == {"stationary"}
    assert all(0 < r["left_elbow_min_deg"] <= 180 for r in rows)
    assert {r["larger_elbow_rom_side"] for r in rows} <= {"left", "right", "unknown"}
    output = export_analysis(result, pose, tmp_path)
    assert (output / "sled_pull_repetitions.csv").is_file()


def test_unusable_pose_yields_no_reps_not_a_crash():
    pose = build_pose("push", phase(3, 1.0), drop=set(range(90)))
    result = analyze_pose(pose, "sled_push")
    assert result.repetitions == []
    assert result.exercise_result.events["torso_length_px"] is None


@pytest.mark.parametrize("exercise,kind", [("sled_push", "push"), ("sled_pull", "pull")])
def test_cli_runs_from_pose_cache(exercise, kind, tmp_path):
    pose = build_pose(kind, phase(5, 1.0), 30 if kind == "push" else 0)
    cache = tmp_path / "cache.npz"
    np.savez_compressed(cache, landmarks=pose.landmarks, detected=pose.detected,
                        metadata=json.dumps(pose.metadata))
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-B", str(root / "src/run_shared_pipeline.py"),
        "--pose-cache", str(cache), "--exercise", exercise, "--output-root", str(tmp_path / "out")],
        cwd=root, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "candidate repetitions" in run.stdout
