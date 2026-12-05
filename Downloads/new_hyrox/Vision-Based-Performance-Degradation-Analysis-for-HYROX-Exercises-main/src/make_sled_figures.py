"""Figures for docs/SLED_ITERATIONS.md from results/sled_iterations/*.json (run sled_experiments.py first)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyrox.degradation import TrendConfig, degradation_summary
from hyrox.degradation_plot import plot_trends
from hyrox.pipeline import analyze_pose
from hyrox.synthetic import FPS, build_pose, phase

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results" / "sled_iterations", ROOT / "docs" / "figures"
BLUE, RED, GREY = "#2c6fbb", "#c0392b", "#888"


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def fig_sl1():
    data = load("sl1")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    rows = data["naive_vs_filtered"]
    x = [r["jitter_px"] for r in rows]
    a.plot(x, [r["naive"]["mean_cycles"] for r in rows], "o-", color=RED, label="unfiltered peaks")
    a.plot(x, [r["filt"]["mean_cycles"] for r in rows], "s-", color=BLUE, label="smoothed + prominence + spacing")
    a.axhline(rows[0]["truth_cycles"], color=GREY, ls="--", label="truth (19)")
    a.set(xlabel="landmark jitter (px, std)", ylabel="cycles detected in 10 s", title="Filtering vs naive peaks")
    a.legend(fontsize=8)
    conf = [c for c in data["smoothing_confound"] if c["smooth_s"] == 0.33]
    steps = [c["steps_per_s"] for c in conf]
    b.plot(steps, [c["amplitude"] for c in conf], "o-", color=RED, label="peak minus trough")
    b.plot(steps, [c["peak_only"] for c in conf], "s-", color=BLUE, label="peak only")
    b.axhline(0.8, color=GREY, ls="--", label="true stride (0.80)")
    b.set(xlabel="cadence (steps/s)", ylabel="measured separation (torso lengths)",
          title="Amplitude depends on cadence; peak does not", ylim=(0.4, 0.9))
    b.legend(fontsize=8)
    fig.savefig(FIG / "sl1_segmentation.png", dpi=130)
    plt.close(fig)


def fig_sl2():
    rows = load("sl2")["rows"]
    policies = ["no_fill", "current_0.15s", "0.5s", "full_1.0s"]
    gaps = [5, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, (metric, title) in zip(axes, (("recall", "Recall"), ("precision", "Precision"),
                                          ("merged_cycles_per_clip", "Merged (2-step) cycles per clip"))):
        for k, policy in enumerate(policies):
            vals = [next(r[metric] for r in rows if r["policy"] == policy and r["gap_frames"] == g) for g in gaps]
            ax.bar(np.arange(3) + k * .2 - .3, vals, .2, label=policy.replace("_", " "))
        ax.set_xticks(range(3), [f"{g} frames\n({g / FPS:.2f} s)" for g in gaps])
        ax.set_title(title, fontsize=10)
        if metric != "merged_cycles_per_clip":
            ax.set_ylim(.8, 1.02)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.savefig(FIG / "sl2_gap_policies.png", dpi=130)
    plt.close(fig)


def fig_sl3():
    n = int(21 * FPS)
    rng = np.random.default_rng(7)
    phi = phase(21, 1.0, .8, turn_period_s=7., dip_s=1.0, dip_factor=.4)
    pose = build_pose("push", phi, 25, jitter_px=2, rng=rng, turn_period_s=7.,
                      amplitude_px=np.linspace(40, 32, n))
    rows = next(t for t in analyze_pose(pose, "sled_push").exercise_result.supplements
                if t.filename.endswith("repetitions.csv")).rows
    plot_trends(degradation_summary(rows, "sled_push", FPS, TrendConfig(exclude_turns=True)),
                FIG / "sl3_trends_demo.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_sl1(); fig_sl2(); fig_sl3()
    print("figures written to", FIG)
