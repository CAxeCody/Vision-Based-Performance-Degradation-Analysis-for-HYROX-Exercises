"""Development experiments for the sled iterations (SL1-SL3) on synthetic clips with known truth.

Usage: python src/sled_experiments.py --part sl1|sl2|sl3 [--seeds N]
Writes results/sled_iterations/<part>.json. Results are controlled-simulation behavior, not accuracy
on real athletes (no sled, occlusion, camera motion or real turn).
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from hyrox.contracts import Options
from hyrox.degradation import TrendConfig, degradation_summary, feature_trend
from hyrox.exercises.cyclic import CycleConfig, build_frame_table
from hyrox.pipeline import analyze_pose
from hyrox.synthetic import FPS, build_pose, phase, truth_peak_frames

OUT = Path(__file__).resolve().parents[1] / "results" / "sled_iterations"
TOL = 3  # frames: boundary tolerance when matching a detected cycle to a truth cycle


def cycles_of(result, kind="sled_push"):
    table = next(t for t in result.exercise_result.supplements if t.filename.endswith("repetitions.csv"))
    return table.rows


def match(detected, truth_peaks, tol=TOL):
    """One-to-one match of (start,end) cycles to consecutive truth peaks. Returns tp, n_det, n_truth, mae."""
    truth = list(zip(truth_peaks[:-1], truth_peaks[1:]))
    used, errors = set(), []
    for s, e in detected:
        best = min(((abs(s - p) + abs(e - q)) / 2, k) for k, (p, q) in enumerate(truth)
                   if k not in used and abs(s - p) <= tol and abs(e - q) <= tol) if any(
            k not in used and abs(s - p) <= tol and abs(e - q) <= tol for k, (p, q) in enumerate(truth)) else None
        if best:
            used.add(best[1])
            errors.append(best[0])
    return len(used), len(detected), len(truth), (float(np.mean(errors)) if errors else None)


def pr(tp, n_det, n_truth):
    return (tp / n_det if n_det else None), (tp / n_truth if n_truth else None)


def sl1(seeds):
    out = {}
    # (a) naive vs filtered detection under landmark jitter
    rows = []
    for jitter in (0, 1, 2, 5):
        agg = dict(naive=[], filt=[])
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            phi = phase(10, 1.0)
            pose = build_pose("push", phi, 25, jitter_px=jitter, rng=rng)
            truth = truth_peak_frames(phi)
            result = analyze_pose(pose, "sled_push")
            det = [(r["start_frame"], r["end_frame"]) for r in cycles_of(result)]
            agg["filt"].append((match(det, truth), len(det)))
            frames = build_frame_table(pose, result.frames, (27, 28), CycleConfig())[0]
            raw = np.array([f["separation_torso_raw"] for f in frames])
            peaks = find_peaks(raw)[0]
            agg["naive"].append((match(list(zip(peaks[:-1], peaks[1:])), truth), len(peaks) - 1))
        row = dict(jitter_px=jitter, truth_cycles=len(truth) - 1)
        for k, v in agg.items():
            tp = sum(m[0] for m, _ in v); nd = sum(m[1] for m, _ in v); nt = sum(m[2] for m, _ in v)
            p, r = pr(tp, nd, nt)
            row[k] = dict(mean_cycles=float(np.mean([c for _, c in v])), precision=p, recall=r)
        rows.append(row)
    out["naive_vs_filtered"] = rows
    # (b) normalization under camera zoom (athlete stays still so it remains in frame)
    zoom_rows = []
    for zoom in (0.6, 1.0, 1.4):
        pose = build_pose("push", phase(8, 1.0), 0, zoom=zoom)
        result = analyze_pose(pose, "sled_push")
        cyc = cycles_of(result)
        torso_px = result.exercise_result.events["torso_length_px"]
        peak = float(np.mean([r["peak_separation_torso"] for r in cyc]))
        zoom_rows.append(dict(zoom=zoom, cycles=len(cyc), torso_length_px=torso_px,
                              peak_separation_px=peak * torso_px, peak_separation_torso=peak))
    out["zoom"] = zoom_rows
    # (c) smoothing/cadence confound: amplitude (peak minus trough) vs peak only; truth = 0.80
    conf = []
    for smooth in (0.33, 0.1):
        for steps in (1.0, 1.5, 2.0, 2.5, 3.0):
            amp, peak = [], []
            for seed in range(max(3, seeds // 3)):
                pose = build_pose("push", phase(10, steps / 2), 25, jitter_px=2, rng=np.random.default_rng(seed))
                cyc = cycles_of(analyze_pose(pose, "sled_push", Options(smooth_s=smooth)))
                amp += [r["separation_amplitude_torso"] for r in cyc]
                peak += [r["peak_separation_torso"] for r in cyc]
            conf.append(dict(smooth_s=smooth, steps_per_s=steps, amplitude=float(np.mean(amp)),
                             peak_only=float(np.mean(peak)), truth=0.80))
    out["smoothing_confound"] = conf
    return out


def sl2(seeds):
    policies = {"no_fill": 0.0, "current_0.15s": 0.15, "0.5s": 0.5, "full_1.0s": 1.0}
    rows = []
    for gap in (0, 5, 10, 20):
        for name, max_gap in policies.items():
            tp = nd = nt = merged = 0
            errors = []
            for seed in range(seeds):
                rng = np.random.default_rng(1000 + seed)
                phi = phase(10, 1.0)
                start = int(rng.integers(30, 270 - max(gap, 1)))
                drop = range(start, start + gap)
                pose = build_pose("push", phi, 25, jitter_px=2, rng=rng, drop=drop)
                truth = truth_peak_frames(phi)
                result = analyze_pose(pose, "sled_push", Options(max_gap_s=max_gap))
                det = [(r["start_frame"], r["end_frame"]) for r in cycles_of(result)]
                a, b, c, mae = match(det, truth)
                tp += a; nd += b; nt += c
                merged += sum((e - s) / FPS >= 0.75 for s, e in det)   # a true cycle lasts 0.5 s
                if mae is not None:
                    errors.append(mae)
            p, r = pr(tp, nd, nt)
            rows.append(dict(gap_frames=gap, policy=name, max_gap_s=max_gap, precision=p, recall=r,
                             boundary_mae_frames=float(np.mean(errors)) if errors else None,
                             merged_cycles_per_clip=merged / seeds))
    return dict(rows=rows, clips_per_cell=seeds)


def trend_labels(rows, exercise, config, fps=FPS, extra=None):
    summary = degradation_summary(rows, exercise, fps, config)
    labels = {f: t["status"] for f, t in summary["trends"].items()}
    if extra:
        key = next(iter(extra))
        keep = [r for r in rows if r["feature_reliability"] == "OK" and not np.isnan(r[key])]
        labels[key] = feature_trend([r["start_frame"] / fps for r in keep], [r[key] for r in keep], config)["status"]
    return labels


def sl3(seeds):
    cfg = TrendConfig()
    out = {}
    def rate(cases, label, feature):
        n = len(cases)
        return dict(clips=n, **{s: sum(c[feature] == s for c in cases) / n
                                for s in ("DECREASING", "INCREASING", "NO_CLEAR_TREND", "INSUFFICIENT_DATA")})
    # (a) steady clips (no change in cadence or stride): false-trend rate
    steady = []
    for seed in range(seeds):
        pose = build_pose("push", phase(20, 1.0), 25, jitter_px=2, rng=np.random.default_rng(2000 + seed))
        steady.append(trend_labels(cycles_of(analyze_pose(pose, "sled_push")), "sled_push", cfg))
    out["steady"] = {f: rate(steady, "steady", f) for f in steady[0]}
    # (b) cadence-only slowdown (2.0 -> 1.5 steps/s, stride unchanged): amplitude vs peak feature
    slow = []
    for seed in range(seeds):
        pose = build_pose("push", phase(20, 1.0, .75), 25, jitter_px=2, rng=np.random.default_rng(3000 + seed))
        slow.append(trend_labels(cycles_of(analyze_pose(pose, "sled_push")), "sled_push", cfg,
                                 extra={"separation_amplitude_torso": 0}))
    out["cadence_slowdown"] = {f: rate(slow, "slow", f) for f in slow[0]}
    # (c) stride shrink (40 -> 30 px, cadence unchanged)
    shrink = []
    for seed in range(seeds):
        n = int(20 * FPS)
        pose = build_pose("push", phase(20, 1.0), 25, jitter_px=2, rng=np.random.default_rng(4000 + seed),
                          amplitude_px=np.linspace(40, 30, n))
        shrink.append(trend_labels(cycles_of(analyze_pose(pose, "sled_push")), "sled_push", cfg,
                                   extra={"separation_amplitude_torso": 0}))
    out["stride_shrink"] = {f: rate(shrink, "shrink", f) for f in shrink[0]}
    # (d) steady pace with cadence dips at turnarounds; random clip start relative to turns
    for name, exclude in (("turns_excluded", True), ("turns_kept", False)):
        cases = []
        for seed in range(seeds):
            rng = np.random.default_rng(5000 + seed)
            offset = float(rng.uniform(0, 5))
            phi = phase(20, 1.0, turn_period_s=5., dip_s=1.0, dip_factor=.4, turn_offset_s=offset)
            pose = build_pose("push", phi, 25, jitter_px=2, rng=rng, turn_period_s=5., turn_offset_s=offset)
            cases.append(trend_labels(cycles_of(analyze_pose(pose, "sled_push")), "sled_push",
                                      TrendConfig(exclude_turns=exclude)))
        out[name] = {"rate_per_min": rate(cases, name, "rate_per_min")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("sl1", "sl2", "sl3"), required=True)
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    result = dict(sl1=sl1, sl2=sl2, sl3=sl3)[args.part](args.seeds)
    result["seeds"] = args.seeds
    (OUT / f"{args.part}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{args.part} done in {time.time() - start:.0f}s -> {OUT / (args.part + '.json')}")


if __name__ == "__main__":
    main()
