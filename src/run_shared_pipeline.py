"""Run an implemented HYROX exercise from raw video or raw MediaPipe pose cache."""
import argparse
from pathlib import Path
from hyrox.contracts import Options
from hyrox.exercises import MODULES, get_exercise
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.pose import get_pose, load_pose_cache
from hyrox.schemas import EXERCISES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--pose-cache", type=Path)
    parser.add_argument("--exercise", choices=sorted(EXERCISES), required=True,
                        help=f"Implemented: {', '.join(MODULES)}; other names are planned")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/pose_cache"))
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--max-gap-s", type=float, default=0.15)
    parser.add_argument("--smooth-s", type=float, default=0.33)
    args = parser.parse_args()
    try:
        module = get_exercise(args.exercise)
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))
    options = Options(args.min_visibility, args.max_gap_s, args.smooth_s)
    pose = load_pose_cache(args.pose_cache) if args.pose_cache else get_pose(args.video, args.cache_dir)
    analysis = analyze_pose(pose, args.exercise, options, module=module)
    output = export_analysis(analysis, pose, args.output_root)
    print(f"Cache: {pose.cache_path}\nOutput: {output}\nFrames: {len(analysis.frames)}; candidate repetitions: {len(analysis.repetitions)}")


if __name__ == "__main__":
    main()
