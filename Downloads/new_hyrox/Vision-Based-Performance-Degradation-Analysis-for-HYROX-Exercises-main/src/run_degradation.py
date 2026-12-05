"""Trend report for a finished sled run directory (outputs/runs/<video_id>/<run_id>)."""
import argparse
import json
from pathlib import Path
from hyrox.degradation import TrendConfig, degradation_summary, load_repetitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--exclude-turn-cycles", action="store_true",
                        help="drop cycles near detected turns (and non-moving push cycles) from trends")
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    exercise = manifest["exercise"]
    table = args.run_dir / f"{exercise}_repetitions.csv"
    if not table.is_file():
        parser.error(f"{table.name} not found; trends exist only for sled_push and sled_pull runs")
    summary = degradation_summary(load_repetitions(table), exercise, manifest["raw_pose_metadata"]["fps"],
                                  TrendConfig(exclude_turns=args.exclude_turn_cycles))
    out = args.run_dir / "degradation"
    out.mkdir(exist_ok=False)  # never overwrite an earlier report
    with (out / "degradation_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    if not args.no_plot:
        try:
            from hyrox.degradation_plot import plot_trends
            plot_trends(summary, out / "degradation_trends.png")
        except ImportError:
            print("matplotlib not installed; skipped the figure (pip install matplotlib)")
    for feature, t in summary["trends"].items():
        pct = t["relative_change_over_clip"]
        print(f"{feature:28s} {t['status']:17s} n={t['n_cycles']:3d}" + (f"  {pct:+.1%} over clip" if pct is not None else ""))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
