"""Video/cache → common features → exercise module → validated structured output."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from copy import deepcopy
import uuid
import numpy as np
from .contracts import Options, ExerciseResult
from .exercises import get_exercise
from .features import frame_features, summarize_repetitions
from .pose import PoseData, validate_pose, file_hash
from .schemas import IDENTITY, validate_rows
from .exports import clean, write_csv, write_json, write_table


@dataclass
class Analysis:
    frames: list
    repetitions: list
    exercise_result: ExerciseResult
    run_id: str
    video_id: str
    pose_variant: str
    options: Options


def analyze_pose(raw_pose, exercise, options=Options(), *, module=None,
                 pose_transform=None, transform_id=None):
    """No writes/inference. Optional transform receives a copy of the raw pose.

    This is a future seam, not a refinement model. Raw visibility, missingness,
    timing and cache remain unchanged; the CLI currently offers raw mode only.
    """
    module = get_exercise(exercise) if module is None else module
    if module.NAME != exercise:
        raise ValueError("Exercise module identity mismatch")
    validate_pose(raw_pose)
    variant, selected = "raw", raw_pose
    if pose_transform is not None:
        if not transform_id:
            raise ValueError("A pose transform requires an explicit transform_id")
        working = PoseData(raw_pose.landmarks.copy(), raw_pose.detected.copy(),
                           deepcopy(raw_pose.metadata), raw_pose.cache_path)
        selected = pose_transform(working)
        validate_pose(selected)
        if selected.landmarks.shape != raw_pose.landmarks.shape:
            raise ValueError("Pose transform changed frame/landmark layout")
        if any(selected.metadata[k] != raw_pose.metadata[k] for k in ("width", "height", "fps", "decoded_frames")):
            raise ValueError("Pose transform changed coordinate system or timebase")
        if not np.array_equal(selected.detected, raw_pose.detected) or not np.array_equal(
            selected.landmarks[:,:,3], raw_pose.landmarks[:,:,3], equal_nan=True
        ) or not np.array_equal(np.isnan(selected.landmarks), np.isnan(raw_pose.landmarks)):
            raise ValueError("Pose transform changed raw visibility or observation masks")
        variant = str(transform_id)
    elif transform_id is not None:
        raise ValueError("transform_id requires a pose transform")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    video_id = raw_pose.metadata.get("source_sha256", "synthetic")[:16]
    frames = frame_features(selected, exercise, run_id, video_id, **asdict(options))
    result = module.analyze(selected, frames, options)
    if not isinstance(result, ExerciseResult):
        raise ValueError("Exercise must return ExerciseResult")
    reps = summarize_repetitions(frames, result.boundaries, selected.metadata["fps"], f"{exercise}:{variant}")
    for rows, kind in ((frames,"frames"),(reps,"repetitions")):
        validate_rows([{k:clean(v) for k,v in r.items()} for r in rows], kind)
    validate_supplements(result.supplements, frames, reps)
    return Analysis(frames, reps, result, run_id, video_id, variant, options)


def validate_supplements(supplements, frames, reps):
    names = {"frames.csv", "repetitions.csv", "events.json", "manifest.json", "reliability.json"}
    for table in supplements:
        if table.filename in names or Path(table.filename).name != table.filename or not table.filename.endswith('.csv'):
            raise ValueError("Supplement requires a unique plain CSV filename")
        names.add(table.filename)
        if table.level not in {"frames", "repetitions"} or not callable(table.validator):
            raise ValueError("Supplement requires a level and validator")
        common = frames if table.level == "frames" else reps
        key = "frame_index" if table.level == "frames" else "rep_id"
        lookup = {row[key]:row for row in common}
        if len(table.rows) != len(common) or len({r[key] for r in table.rows}) != len(common):
            raise ValueError("Supplement must have one row per common frame/rep")
        cleaned = [{k:clean(v) for k,v in r.items()} for r in table.rows]
        if any(set(r) != set(table.fields) for r in cleaned):
            raise ValueError("Supplement fields do not match contract")
        table.validator(cleaned)
        for row in table.rows:
            if row[key] not in lookup or any(row[k] != lookup[row[key]][k] for k in IDENTITY):
                raise ValueError("Supplement identity does not match common table")


def export_analysis(analysis, raw_pose, output_root):
    output = Path(output_root) / analysis.video_id / analysis.run_id
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "frames.csv", analysis.frames, "frames")
    write_csv(output / "repetitions.csv", analysis.repetitions, "repetitions")
    for table in analysis.exercise_result.supplements:
        write_table(output/table.filename, table.rows, table.fields, table.validator)
    write_json(output / "events.json", analysis.exercise_result.events)
    side = analysis.frames[0]["selected_side"]
    write_json(output / "reliability.json", dict(
        pose_detected_fraction=float(raw_pose.detected.mean()), selected_side=side,
        knee_observed_fraction=float(np.mean([np.isfinite(r['knee_raw_deg']) for r in analysis.frames])),
        hip_observed_fraction=float(np.mean([np.isfinite(r[f'{side}_hip_deg']) for r in analysis.frames])),
        knee_interpolated_frames=sum(r['knee_interpolated'] for r in analysis.frames),
        knee_unfilled_frames=sum(not np.isfinite(r['knee_filled_deg']) for r in analysis.frames)))
    source_root = Path(__file__).parent
    write_json(output / "manifest.json", dict(schema_version="1.0", run_id=analysis.run_id,
        video_id=analysis.video_id, exercise=analysis.frames[0]["exercise"], pose_variant=analysis.pose_variant,
        options=asdict(analysis.options), exercise_parameters=analysis.exercise_result.parameters,
        raw_pose_metadata=raw_pose.metadata, raw_cache_path=str(raw_pose.cache_path.resolve()),
        raw_cache_sha256=file_hash(raw_pose.cache_path) if raw_pose.cache_path.is_file() else None,
        geometry="2D pixel coordinates; image y increases downward",
        source_sha256={str(p.relative_to(source_root)):file_hash(p) for p in sorted(source_root.rglob('*.py'))}))
    return output
