"""Read frozen shared exports without requiring pose caches or changing schemas."""
import csv
import json
import math
from pathlib import Path

from ..pose import file_hash
from ..schemas import IDENTITY, validate_rows
from ..exercises.wall_ball import validate_extras

INPUT_FILES = ("manifest.json", "frames.csv", "repetitions.csv",
               "wall_ball_frames.csv", "wall_ball_repetitions.csv")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_run(directory):
    directory = Path(directory).resolve()
    hashes = {name: file_hash(directory/name) for name in INPUT_FILES}
    manifest = read_json(directory/"manifest.json")
    if manifest.get("exercise") != "wall_ball" or manifest.get("pose_variant") != "raw":
        raise ValueError("Expected frozen raw Wall Ball exports")
    frames, reps, extra, rep_extra = [read_csv(directory/name) for name in INPUT_FILES[1:]]
    validate_rows(frames, "frames")
    validate_rows(reps, "repetitions")
    validate_extras(extra, "frames")
    validate_extras(rep_extra, "repetitions")
    meta = manifest["raw_pose_metadata"]
    fps = float(meta["fps"])
    if not math.isfinite(fps) or fps <= 0 or not frames or len(frames) != len(extra) or len(frames) != meta["decoded_frames"]:
        raise ValueError("Invalid timebase/frame counts")
    for table in (frames, reps, extra, rep_extra):
        for row in table:
            if any(row[k] != str(manifest[k]) for k in IDENTITY):
                raise ValueError("Mixed video/run/schema identity")
    side = frames[0]["selected_side"]
    for f, (row, supplement) in enumerate(zip(frames, extra)):
        if row["selected_side"] != side or supplement["selected_side"] != side:
            raise ValueError("Side changes within frozen run")
        for r in (row, supplement):
            if int(r["frame_index"]) != f or not math.isclose(float(r["timestamp_s"]), f/fps, abs_tol=1e-7):
                raise ValueError("Frame/time synchronization mismatch")
    indexed = {int(r["rep_id"]): r for r in rep_extra}
    if set(indexed) != {int(r["rep_id"]) for r in reps}:
        raise ValueError("Rep supplement join mismatch")
    for rep in reps:
        start, end = int(rep["start_frame"]), int(rep["end_frame"])
        sub = indexed[int(rep["rep_id"])]
        bottom, extension = int(sub["bottom_frame"]), int(sub["extension_frame"])
        if rep["selected_side"] != side or not 0 <= start < bottom < extension < end <= len(frames):
            raise ValueError("Invalid half-open rep/event boundaries")
        for name, expected in (("start_s", start/fps), ("end_s", end/fps), ("duration_s", (end-start)/fps)):
            if not math.isclose(float(rep[name]), expected, abs_tol=1e-7):
                raise ValueError("Rep timebase mismatch")
        for name, expected in (("descent_s", (bottom-start)/fps), ("ascent_s", (extension-bottom)/fps), ("recovery_s", (end-extension)/fps)):
            if not math.isclose(float(sub[name]), expected, abs_tol=1e-7):
                raise ValueError("Phase timebase mismatch")
    return dict(directory=directory, manifest=manifest, frames=frames, reps=reps,
                extras=extra, rep_extras=indexed, fps=fps, hashes=hashes)


def assert_unchanged(run):
    if any(file_hash(run["directory"]/name) != digest for name, digest in run["hashes"].items()):
        raise RuntimeError("Frozen source files changed during feedback analysis")
