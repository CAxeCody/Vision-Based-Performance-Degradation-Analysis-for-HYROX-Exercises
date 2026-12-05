"""Review figure: per-cycle features with robust trend lines, turns and exclusions marked."""
def plot_trends(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    features = list(summary["trends"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), constrained_layout=True)
    colors = dict(DECREASING="#c0392b", INCREASING="#c0392b", NO_CLEAR_TREND="#555", INSUFFICIENT_DATA="#999")
    for ax, feature in zip(axes.ravel(), features):
        trend = summary["trends"][feature]
        for c in summary["cycles"]:
            v = c["values"][feature]
            if v is None:
                continue
            if c["excluded_for"] is None:
                ax.scatter(c["start_s"], v, s=22, marker="o", color="#2c6fbb", zorder=3)
            else:
                ax.scatter(c["start_s"], v, s=26, marker="x", color="#999", linewidths=1, zorder=3)
        for t in summary["lengths"]["turn_times_s"]:
            ax.axvline(t, color="#bbb", ls="--", lw=1)
        if trend["intercept"] is not None:
            xs = [min(c["start_s"] for c in summary["cycles"]), max(c["start_s"] for c in summary["cycles"])]
            slope = trend["slope_per_min"] / 60
            ax.plot(xs, [trend["intercept"] + slope * x for x in xs], color=colors[trend["status"]], lw=2)
        change = trend["relative_change_over_clip"]
        label = trend["status"].replace("_", " ").lower()
        ax.set_title(f"{feature}: {label}" + (f" ({change:+.0%} over clip)" if change is not None else ""),
                     fontsize=10, color=colors[trend["status"]])
        ax.set_xlabel("time (s)")
        ax.grid(alpha=.25)
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    ex = summary["excluded_cycles"]
    fig.suptitle(f"{summary['exercise']}: {summary['n_cycles']} cycles; excluded "
                 f"{ex['reliability']} low-reliability, {ex['near_turn']} near turns, {ex['not_moving']} not moving "
                 f"(x = excluded, dashed = turn)", fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)
