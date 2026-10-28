"""Additive shared-pipeline entry point; never invokes or modifies legacy scripts."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import uuid
from hyrox.exports import write_csv, write_json
from hyrox.features import frame_features, summarize_repetitions, angle_correction_report
from hyrox.pose import get_pose, file_hash
from hyrox.schemas import EXERCISES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--exercise", choices=sorted(EXERCISES), required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/shared"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/pose_cache"))
    parser.add_argument("--boundaries", type=Path, help="Existing CSV with rep/start_frame/end_frame, or rep_id instead of rep")
    parser.add_argument("--segment", action="store_true", help="Detect Wall Ball cycles from cached knee features")
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--max-gap-s", type=float, default=0.15)
    parser.add_argument("--smooth-s", type=float, default=0.33)
    args = parser.parse_args()
    if args.segment and (args.boundaries or args.exercise != "wall_ball"):
        parser.error("--segment currently supports wall_ball only and cannot be combined with --boundaries")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    pose = get_pose(args.video, args.cache_dir)
    video_id = pose.metadata["source_sha256"][:16]
    frames = frame_features(pose, args.exercise, run_id, video_id, args.min_visibility, args.max_gap_s, args.smooth_s)
    boundaries = []
    if args.boundaries:
        with args.boundaries.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                boundaries.append(dict(rep_id=int(row.get("rep_id", row.get("rep", ""))),
                                       start_frame=int(row["start_frame"]), end_frame=int(row["end_frame"]),
                                       complete=int(row.get("complete", "0"))))
    detection = None
    if args.segment:
        from hyrox.exercises.wall_ball import WallBallConfig, segment_repetitions, extract_frame_features, summarize_features
        config = WallBallConfig(min_visibility=args.min_visibility, max_gap_s=args.max_gap_s, smooth_s=args.smooth_s)
        detection = segment_repetitions(pose, frames, config)
        boundaries = detection["boundaries"]
    boundary_source = "wall_ball_v2_pixel_shared" if args.segment else (
        str(args.boundaries.resolve()) if args.boundaries else "none")
    reps = summarize_repetitions(frames, boundaries, pose.metadata["fps"], boundary_source)
    output = args.output_root / video_id / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "frames.csv", frames, "frames")
    write_csv(output / "repetitions.csv", reps, "repetitions")
    if detection is not None:
        # Exercise supplements join onto unchanged Phase 1 common tables.
        from hyrox.exercises.wall_ball import export_extras
        extras = extract_frame_features(pose, frames, config)
        rep_extras = summarize_features(frames, extras, boundaries, pose.metadata["fps"], config)
        export_extras(output, frames, extras, reps, rep_extras)
        write_json(output / "events.json", detection)
    write_json(output / "angle_correction.json", angle_correction_report(pose, args.min_visibility))
    manifest = dict(pose.metadata, run_id=run_id, video_id=video_id, exercise=args.exercise,
                    schema_version="1.0", cache_path=str(pose.cache_path.resolve()),
                    feature_config=dict(min_visibility=args.min_visibility, max_gap_s=args.max_gap_s,
                                        smooth_s=args.smooth_s, smoothed_angle_clipping=[0, 180]),
                    boundaries_sha256=file_hash(args.boundaries) if args.boundaries else None,
                    boundary_policy=("Detected candidate motion cycles; exercise validity unverified" if args.segment else
                                     "Imported boundaries are not re-detected or validated as exercise rules"),
                    code_sha256={str(p.relative_to(Path(__file__).parent)): file_hash(p)
                                 for p in [Path(__file__), *sorted((Path(__file__).parent / 'hyrox').rglob('*.py'))]})
    if args.segment:
        from dataclasses import asdict
        manifest["wall_ball_config"] = asdict(config)
    write_json(output / "manifest.json", manifest)
    print(f"Cache: {pose.cache_path}\nOutput: {output}\nFrames: {len(frames)}; repetitions: {len(reps)}")


if __name__ == "__main__":
    main()
