"""Reproducible cache-only Wall Ball integration and controlled comparisons."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import uuid
import numpy as np
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pose import load_pose_cache, get_pose, file_hash, PoseData
from .features import frame_features, summarize_repetitions, angle_correction_report
from .signals import smooth_finite_runs
from .exports import write_csv, write_json, write_table
from .exercises.wall_ball import (WallBallConfig, segment_signal, segment_repetitions,
    extract_frame_features, summarize_features, export_extras)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def legacy_smooth(raw, fps, smooth_s):
    """Explicit ablation only: reproduce legacy unbounded fill and SG settings."""
    raw = np.asarray(raw)
    good = np.isfinite(raw)
    if good.sum() < 7:
        return np.full(raw.shape, np.nan)
    filled = np.interp(np.arange(len(raw)), np.flatnonzero(good), raw[good])
    window = max(5, round(smooth_s * fps))
    window += 1 - window % 2
    window = min(window, len(raw) if len(raw) % 2 else len(raw) - 1)
    return savgol_filter(filled, window, 2)


def cache_for_video(video, cache_dir, explicit=None, allow_inference=False):
    digest = file_hash(video)
    if explicit:
        pose = load_pose_cache(explicit)
        if pose.metadata["source_sha256"] != digest:
            raise ValueError("Explicit pose cache does not match source video")
        return pose
    # A cache-only default avoids inference even if the runtime package version changed.
    from .pose import POSE_CONFIG
    matches = []
    for path in sorted(Path(cache_dir).glob("pose-*.npz")):
        pose = load_pose_cache(path)
        if pose.metadata["source_sha256"] == digest and pose.metadata["config"] == POSE_CONFIG:
            matches.append(pose)
    if len(matches) > 1:
        raise ValueError("Multiple matching caches: select one with --pose-cache")
    if matches:
        return matches[0]
    if allow_inference:
        return get_pose(video, cache_dir)
    raise FileNotFoundError("No matching pose cache. Supply --pose-cache or explicitly use --allow-inference")


def sensitivity(pose, frames, config):
    rows = []
    grid = dict(smooth_s=[0.20, 0.25, 0.33, 0.40, 0.50], prominence_deg=[10., 18., 25., 35.],
                min_rep_s=[0.45, 0.65, 0.85, 1.0], min_standing_deg=[150., 155., 160., 165., 170.],
                plateau_tol_deg=[2., 4., 6.], descent_drop_deg=[8., 12., 16.], min_rom_deg=[30., 40., 50.])
    fps = pose.metadata["fps"]
    for parameter, choices in grid.items():
        for value in choices:
            current = replace(config, **{parameter: value})
            signal = [r["knee_smoothed_deg"] for r in frames]
            if parameter == "smooth_s":
                signal = np.clip(smooth_finite_runs([r["knee_filled_deg"] for r in frames], fps, value), 0, 180)
            result = segment_signal(signal, fps, current)
            rows.append(dict(parameter=parameter, value=value, bottom_count=len(result["bottoms"]),
                             bottom_frames=";".join(str(b["bottom_frame"]) for b in result["bottoms"]),
                             rep_count=len(result["boundaries"]),
                             extension_frames=";".join(str(b["extension_frame"]) for b in result["boundaries"]),
                             intervals=";".join(f"{b['start_frame']}:{b['end_frame']}" for b in result["boundaries"])))
    return rows


def figures(output, pose, frames, normalized, extras, norm_extras, variants, archived, old_frames,
            comparisons, old_reps):
    fps = pose.metadata["fps"]
    time = np.arange(len(frames)) / fps
    side = frames[0]["selected_side"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for ax, (name, label) in zip(axes, [("knee", "Knee angle (deg)"), ("hip", "Hip angle (deg)"), ("torso", "Torso lean (deg)")]):
        if name == "torso":
            old = [r[f"{side}_torso_lean_deg"] for r in norm_extras]
            new = [r[f"{side}_torso_lean_deg"] for r in extras]
        else:
            old = [r[f"{side}_{name}_deg"] for r in normalized]
            new = [r[f"{side}_{name}_deg"] for r in frames]
        ax.plot(time, old, label="Same cache / normalized coordinates", color="tab:orange", alpha=.85)
        ax.plot(time, new, label="Same cache / pixel coordinates", color="tab:blue")
        source = {"knee": "knee_deg", "hip": "hip_deg", "torso": "torso_lean_deg"}[name]
        if len(old_frames) == len(time):
            ax.plot(time, [float(r[source]) if r[source] else np.nan for r in old_frames],
                    color="gray", ls=":", lw=1, label="Archived legacy observations")
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Coordinate correction only: identical cached observations, no parameter tuning")
    fig.tight_layout()
    fig.savefig(output / "comparison_angles.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    colors = ["tab:orange", "tab:purple", "tab:blue"]
    for (name, value), color in zip(variants.items(), colors):
        signal, result = value
        axes[0].plot(time, signal, label=name, color=color, alpha=.8)
        bottom = [r["bottom_frame"] for r in result["bottoms"]]
        axes[0].scatter(np.array(bottom)/fps, np.asarray(signal)[bottom], color=color, marker="o", s=28)
    axes[0].plot([float(r["time_s"]) for r in archived], [float(r["smoothed_deg"]) for r in archived],
                 color="gray", ls=":", label="Archived legacy signal")
    axes[0].set_ylabel("Smoothed knee (deg)")
    axes[0].legend(fontsize=8)
    for row_index, ((name, (_, result)), color) in enumerate(zip(variants.items(), colors)):
        for boundary in result["boundaries"]:
            start, end = boundary["start_frame"]/fps, boundary["end_frame"]/fps
            axes[1].broken_barh([(start, end-start)], (row_index-.18, .36), facecolors=color,
                                edgecolors="white", linewidth=1.5, alpha=.65)
            axes[1].scatter(boundary["bottom_frame"]/fps, row_index, c="black", marker="o", s=25)
            axes[1].scatter(boundary["extension_frame"]/fps, row_index, c="black", marker="s", s=20)
        for b in result["boundaries"]:
            axes[0].axvline(b["start_frame"]/fps, color=color, ls="--", alpha=.35)
    axes[1].set_yticks(range(len(variants)), list(variants))
    axes[1].set_xlabel("Time (s); bars = [onset,next onset); dot = bottom; square = extension")
    axes[0].grid(alpha=.2)
    axes[1].grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "comparison_events.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    specs = [("knee_rom", "Knee raw cycle ROM (deg)"), ("hip_rom", "Hip raw cycle ROM (deg)"),
             ("torso_lean", "Max squat torso lean (deg)"), ("duration", "Rep duration (s)")]
    ids = [r["legacy_rep_id"] for r in comparisons]
    for ax, (key, title) in zip(axes.flat, specs):
        ax.plot(ids, [r[f"legacy_{key}"] for r in comparisons], "o--", label="Archived legacy")
        ax.plot(ids, [r[f"fixed_pixel_{key}"] for r in comparisons], "s-", label="Pixel / legacy intervals")
        ax.plot(ids, [r[f"new_{key}"] for r in comparisons], "^-", label="Pixel / re-detected intervals")
        ax.set(title=title, xlabel="Matched legacy rep ID")
        ax.set_xticks(ids)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison_rep_features.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for joint in ("shoulder", "wrist", "hip", "knee", "ankle"):
        axes[0].plot(time, [r[f"{side}_{joint}_visibility"] for r in extras], label=joint)
    axes[0].axhline(.5, ls="--", color="gray")
    axes[0].set_ylabel("Selected-side visibility")
    axes[0].legend(ncol=5, fontsize=8)
    masks = np.array([[int(np.isfinite(r["knee_raw_deg"])) for r in frames],
                      [int(np.isfinite(r[f"{side}_hip_deg"])) for r in frames],
                      [r["knee_interpolated"] for r in frames]])
    axes[1].imshow(masks, aspect="auto", interpolation="nearest", cmap="Greys", vmin=0, vmax=1,
                   extent=(-.5/fps, (len(frames)-.5)/fps, 2.5, -.5))
    axes[1].set_yticks([0,1,2], ["Knee observed", "Hip observed", "Knee filled"])
    axes[1].set_title("Masks: black = 1, white = 0; filled is distinct from observed", fontsize=10)
    for name in EXTRA_NAMES:
        axes[2].step(time, [int(np.isfinite(r[f"{side}_{name}"])) for r in extras], label=name, alpha=.75)
    axes[2].set(xlabel="Time (s)", ylabel="Extra feature observed (0/1)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison_reliability.png", dpi=160)
    plt.close(fig)


EXTRA_NAMES = ("torso_lean_deg", "depth_torso", "wrist_height_torso")


def contact_sheet(video, pose, output, boundaries):
    """Decode source video only, never run a pose estimator. Human inspection aid."""
    import cv2
    indices = {0, 9, 20, len(pose.landmarks)-1}
    for b in boundaries:
        for event in ("start_frame", "bottom_frame", "extension_frame", "end_frame"):
            indices.add(b[event])
        for offset in (-3, 3):
            indices.add(b["bottom_frame"]+offset)
    indices = sorted(i for i in indices if 0 <= i < len(pose.landmarks))
    cap = cv2.VideoCapture(str(video))
    fig, axes = plt.subplots(int(np.ceil(len(indices)/4)), 4, figsize=(16, 2.65*np.ceil(len(indices)/4)))
    try:
        for ax, index in zip(axes.flat, indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Could not decode review frame {index}")
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            events = [f"R{b['rep_id']} {key.removesuffix('_frame')}" for b in boundaries
                      for key in ("start_frame", "bottom_frame", "extension_frame", "end_frame") if b[key] == index]
            ax.set_title(f"f{index} / {index/pose.metadata['fps']:.3f}s " + ', '.join(events), fontsize=9)
            ax.axis("off")
        for ax in list(axes.flat)[len(indices):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / "video_event_review.png", dpi=130)
        plt.close(fig)
    finally:
        cap.release()


def run(args):
    config = WallBallConfig()
    pose = cache_for_video(args.video, args.cache_dir, args.pose_cache, args.allow_inference)
    cache_hash_before = file_hash(pose.cache_path)
    fps = pose.metadata["fps"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    video_id = pose.metadata["source_sha256"][:16]
    output = args.output_root / video_id / run_id
    output.mkdir(parents=True, exist_ok=False)
    frames = frame_features(pose, "wall_ball", run_id, video_id, config.min_visibility, config.max_gap_s, config.smooth_s)
    extras = extract_frame_features(pose, frames, config)
    detection = segment_repetitions(pose, frames, config)
    reps = summarize_repetitions(frames, detection["boundaries"], fps, "wall_ball_v2_pixel_shared")
    rep_extras = summarize_features(frames, extras, detection["boundaries"], fps, config)
    write_csv(output / "frames.csv", frames, "frames")
    write_csv(output / "repetitions.csv", reps, "repetitions")
    export_extras(output, frames, extras, reps, rep_extras)
    write_json(output / "events.json", detection)
    write_json(output / "angle_correction.json", angle_correction_report(pose))

    # Controlled normalized-coordinate branch: same cached arrays and model output.
    norm_pose = PoseData(pose.landmarks, pose.detected, dict(pose.metadata, width=1, height=1), pose.cache_path)
    normalized = frame_features(norm_pose, "wall_ball", run_id, video_id)
    norm_extras = extract_frame_features(norm_pose, normalized, config)
    old_signal = legacy_smooth([r["knee_raw_deg"] for r in normalized], fps, config.smooth_s)
    pixel_legacy_signal = legacy_smooth([r["knee_raw_deg"] for r in frames], fps, config.smooth_s)
    variants = {"Normalized + legacy fill": (old_signal, segment_signal(old_signal, fps, config)),
                "Pixel + legacy fill": (pixel_legacy_signal, segment_signal(pixel_legacy_signal, fps, config)),
                "Pixel + shared gaps": (np.array([r["knee_smoothed_deg"] for r in frames]), detection)}
    archive = args.legacy_results
    archived = read_csv(archive / "knee_angles.csv")
    old_frames = read_csv(archive / "multi_features_frames.csv")
    old_reps = read_csv(archive / "multi_features_reps.csv")
    old_bounds_csv = read_csv(archive / "rep_boundaries_v2.csv")
    if len(archived) != len(frames) or len(old_frames) != len(frames):
        raise ValueError("Legacy comparison frame counts do not match source")
    old_boundaries = [dict(rep_id=int(r["rep"]), start_frame=int(r["start_frame"]), bottom_frame=int(r["bottom_frame"]),
                           extension_frame=int(r["extension_frame"]), end_frame=int(r["end_frame"]), complete=1) for r in old_bounds_csv]
    fixed_reps = summarize_repetitions(frames, old_boundaries, fps, "legacy_fixed_intervals")
    fixed_extra = summarize_features(frames, extras, old_boundaries, fps, config)
    norm_fixed_reps = summarize_repetitions(normalized, old_boundaries, fps, "legacy_fixed_intervals")
    norm_fixed_extra = summarize_features(normalized, norm_extras, old_boundaries, fps, config)
    comparisons = []
    used_new = set()
    for i, old in enumerate(old_reps):
        # Match by nearest bottom, not by assuming counts/IDs must agree.
        options = [(abs(b["bottom_frame"]-int(old["bottom_frame"])), j) for j,b in enumerate(detection["boundaries"]) if j not in used_new]
        distance, j = min(options) if options else (float("inf"), None)
        matched = j is not None and distance <= round(.3*fps)
        if matched:
            used_new.add(j)
        row = dict(legacy_rep_id=int(old["rep"]), matched_new_rep_id=reps[j]["rep_id"] if matched else "")
        for label, common, extra in (("normalized_fixed", norm_fixed_reps[i], norm_fixed_extra[i]),
                                     ("fixed_pixel", fixed_reps[i], fixed_extra[i]),
                                     ("new", reps[j] if matched else {}, rep_extras[j] if matched else {})):
            for metric, source in (("knee_rom", "knee_rom_raw_cycle_deg"), ("hip_rom", "hip_rom_raw_cycle_deg"), ("duration", "duration_s")):
                row[f"{label}_{metric}"] = common.get(source, np.nan)
            row[f"{label}_torso_lean"] = extra.get("max_torso_lean_squat_deg", np.nan)
        for metric, source in (("knee_rom", "knee_rom_deg"), ("hip_rom", "hip_rom_deg"),
                               ("duration", "duration_s"), ("torso_lean", "max_torso_lean_squat_deg")):
            row[f"legacy_{metric}"] = float(old[source]) if old[source] else np.nan
        for label, boundary in (("legacy", old_boundaries[i]), ("new", detection["boundaries"][j] if matched else {})):
            for key in ("start_frame", "bottom_frame", "extension_frame", "end_frame"):
                row[f"{label}_{key}"] = boundary.get(key, np.nan)
                row[f"{label}_{key.removesuffix('_frame')}_s"] = boundary[key]/fps if key in boundary else np.nan
        comparisons.append(row)
    write_table(output / "comparison_repetitions.csv", comparisons, tuple(comparisons[0]) if comparisons else ("legacy_rep_id",))
    controlled = []
    for name, (_, result) in variants.items():
        for b in result["bottoms"]:
            match = next((r for r in result["boundaries"] if r["bottom_frame"] == b["bottom_frame"]), {})
            controlled.append(dict(variant=name, **b, start_frame=match.get("start_frame", ""),
                                   end_frame=match.get("end_frame", ""), extension_frame=match.get("extension_frame", "")))
    write_table(output / "comparison_events.csv", controlled, tuple(controlled[0]) if controlled else ("variant",))
    sweep = sensitivity(pose, frames, config)
    write_table(output / "parameter_sensitivity.csv", sweep, tuple(sweep[0]))
    figures(output, pose, frames, normalized, extras, norm_extras, variants, archived, old_frames, comparisons, old_reps)
    contact_sheet(args.video, pose, output, detection["boundaries"])
    side = frames[0]["selected_side"]
    reliability = dict(selected_side=side, frames=len(frames), pose_detected_fraction=float(pose.detected.mean()),
                       knee_observed_fraction=float(np.mean([np.isfinite(r["knee_raw_deg"]) for r in frames])),
                       hip_observed_fraction=float(np.mean([np.isfinite(r[f"{side}_hip_deg"]) for r in frames])),
                       knee_interpolated_frames=sum(r["knee_interpolated"] for r in frames),
                       knee_unfilled_frames=sum(not np.isfinite(r["knee_filled_deg"]) for r in frames),
                       rep_reliability=[r["feature_reliability"] for r in rep_extras])
    visibility_rows = []
    for side_name in ("left", "right"):
        for joint in ("shoulder", "wrist", "hip", "knee", "ankle"):
            values = np.array([r[f"{side_name}_{joint}_visibility"] for r in extras])
            good = values[np.isfinite(values)]
            visibility_rows.append(dict(side=side_name, landmark=joint,
                available_fraction=float(np.isfinite(values).mean()),
                above_visibility_threshold_fraction=float(np.mean(np.isfinite(values) & (values >= config.min_visibility))),
                mean_visibility=float(good.mean()) if len(good) else np.nan,
                min_visibility=float(good.min()) if len(good) else np.nan))
    write_table(output / "visibility_summary.csv", visibility_rows, tuple(visibility_rows[0]))
    write_json(output / "reliability.json", reliability)
    archive_files = [archive/name for name in ("knee_angles.csv", "multi_features_frames.csv", "multi_features_reps.csv",
                                              "rep_boundaries_v2.csv", "detected_reps.csv")]
    write_json(output / "manifest.json", dict(schema_version="1.0", exercise_module_version="wall_ball_2.0",
        run_id=run_id, video_id=video_id, pose_metadata=pose.metadata, config=asdict(config),
        cache_path=str(pose.cache_path.resolve()), cache_sha256=cache_hash_before,
        cache_unchanged=(cache_hash_before == file_hash(pose.cache_path)), parameters_adjusted=False,
        parameter_selection="Legacy defaults retained; sensitivity is descriptive, not count-target optimization",
        source_sha256={str(p.relative_to(Path(__file__).parents[1])): file_hash(p)
                       for p in Path(__file__).parent.rglob('*.py')},
        archived_sha256={str(p):file_hash(p) for p in archive_files}))
    write_report(output, pose, detection, variants, comparisons, reliability, sweep)
    print(f"Output: {output}\nBottoms: {[b['bottom_frame'] for b in detection['bottoms']]}\nReps: {len(reps)}\nReliability: {reliability}")
    return output


def write_report(output, pose, detection, variants, comparisons, reliability, sweep):
    lines = ["# Wall Ball Phase 2 — 自动生成数值报告", "",
        "此报告来自同一份 Pose Cache。未重新运行 MediaPipe；未调整旧分段参数。",
        "旧归一化角度、像素角度、共享缺失处理三条分支分别对比，控制坐标与信号处理因素。", "",
        "## 事件与动作区间", "", "| 分支 | Bottom 帧 | [start,end) 帧 | extension 帧 |", "|---|---|---|---|"]
    for name, (_, result) in variants.items():
        lines.append(f"| {name} | {[r['bottom_frame'] for r in result['bottoms']]} | {[(r['start_frame'],r['end_frame']) for r in result['boundaries']]} | {[r['extension_frame'] for r in result['boundaries']]} |")
    lines += ["", "## 与存档结果对比", "", "| Rep | 旧 start/end (s) | 新 start/end (s) | 旧→新 knee ROM | 旧→新 hip ROM | 旧→新 torso lean | 旧→新 duration (s) |", "|---|---|---|---|---|---|---|"]
    for r in comparisons:
        lines.append(f"| {r['legacy_rep_id']} | {r['legacy_start_s']:.4f}/{r['legacy_end_s']:.4f} | {r['new_start_s']:.4f}/{r['new_end_s']:.4f} | {r['legacy_knee_rom']:.3f}→{r['new_knee_rom']:.3f} | {r['legacy_hip_rom']:.3f}→{r['new_hip_rom']:.3f} | {r['legacy_torso_lean']:.3f}→{r['new_torso_lean']:.3f} | {r['legacy_duration']:.4f}→{r['new_duration']:.4f} |")
    lines += ["", "`comparison_repetitions.csv` 另外提供 normalized_fixed / fixed_pixel / new 三组，",
              "以固定旧边界隔离坐标修正，再比较新边界造成的统计窗口变化。", "", "## 可靠性", "", "```json", json.dumps(reliability, indent=2), "```", "",
              "## 参数敏感性", "", "| 单因素参数 | 测试范围 | Bottom 数量范围 | Rep 数量范围 |", "|---|---|---|---|"]
    for parameter in dict.fromkeys(r["parameter"] for r in sweep):
        selected = [r for r in sweep if r["parameter"] == parameter]
        lines.append(f"| {parameter} | {[r['value'] for r in selected]} | {min(r['bottom_count'] for r in selected)}–{max(r['bottom_count'] for r in selected)} | {min(r['rep_count'] for r in selected)}–{max(r['rep_count'] for r in selected)} |")
    lines += ["", "边界随参数变化详见 parameter_sensitivity.csv；此扫描只检验当前短视频的局部稳定性，不证明跨视频泛化。",
              "缺失值未补零；短缺口插值有标记；未填补缺口不能跨越分段。所有完整周期仍是候选运动周期，触靶和规则有效性未验证。",
              "原视频帧审核图为 video_event_review.png；视觉检查结论和测试结果另见 docs/PHASE2_WALL_BALL.md。"]
    with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("data/wall_ball1.mp4"))
    parser.add_argument("--pose-cache", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/pose_cache"))
    parser.add_argument("--allow-inference", action="store_true")
    parser.add_argument("--legacy-results", type=Path, default=Path("results"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/wall_ball_v2"))
    run(parser.parse_args())
