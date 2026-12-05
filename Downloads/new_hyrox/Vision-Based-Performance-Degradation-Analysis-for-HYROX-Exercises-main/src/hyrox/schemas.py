"""Small strict CSV contracts, shared by all three exercises."""
import math

VERSION = "1.0"
EXERCISES = {"wall_ball", "sandbag_lunge", "sled_push", "sled_pull", "burpee_broad_jump"}
IDENTITY = ("schema_version", "run_id", "video_id", "exercise")
FRAME_FIELDS = IDENTITY + (
    "frame_index", "timestamp_s", "pose_detected", "selected_side",
    "left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg",
    "knee_raw_deg", "knee_filled_deg", "knee_smoothed_deg", "knee_interpolated",
)
REP_FIELDS = IDENTITY + (
    "rep_id", "start_frame", "end_frame", "start_s", "end_s", "duration_s",
    "boundary_source", "complete", "validity", "selected_side",
    "knee_rom_raw_cycle_deg", "hip_rom_raw_cycle_deg", "knee_valid_fraction",
    "hip_valid_fraction", "knee_interpolated_fraction",
)


def missing(value):
    return value is None or (isinstance(value, str) and value == "")


def number(value, name, optional=False):
    if optional and missing(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field {name}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite field {name}; use empty CSV fields")
    return result


def integer(value, name):
    result = number(value, name)
    if result != int(result) or result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(result)


def boolean(value, name):
    if str(value) not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return int(value)


def validate_rows(rows, kind):
    if kind not in {"frames", "repetitions"}:
        raise ValueError("Unknown schema")
    fields = FRAME_FIELDS if kind == "frames" else REP_FIELDS
    previous_end, previous_time, ids, identity = 0, -1.0, set(), None
    for index, row in enumerate(rows):
        if set(row) != set(fields):
            raise ValueError(f"Row {index}: fields must match {kind} schema exactly")
        current = tuple(row[k] for k in IDENTITY)
        if identity is not None and current != identity:
            raise ValueError("Mixed run/video/exercise identities")
        identity = current
        if row["schema_version"] != VERSION or row["exercise"] not in EXERCISES:
            raise ValueError("Unsupported schema version or exercise")
        if not row["run_id"] or not row["video_id"]:
            raise ValueError("run_id and video_id are required")
        if row["selected_side"] not in {"left", "right"}:
            raise ValueError("selected_side must be left or right")
        if kind == "frames":
            if integer(row["frame_index"], "frame_index") != index:
                raise ValueError("Frames must be consecutive, starting at zero")
            timestamp = number(row["timestamp_s"], "timestamp_s")
            if timestamp < 0 or timestamp <= previous_time:
                raise ValueError("Timestamps must be nonnegative and strictly increasing")
            previous_time = timestamp
            detected = boolean(row["pose_detected"], "pose_detected")
            interpolated = boolean(row["knee_interpolated"], "knee_interpolated")
            for name in fields[8:]:
                if name == "knee_interpolated":
                    continue
                value = number(row[name], name, optional=True)
                if value is not None and not 0 <= value <= 180:
                    raise ValueError(f"{name} outside [0,180]")
            side_raw = row[f"{row['selected_side']}_knee_deg"]
            if missing(side_raw) != missing(row["knee_raw_deg"]) or (
                not missing(side_raw) and float(side_raw) != float(row["knee_raw_deg"])
            ):
                raise ValueError("Selected knee does not match bilateral measurement")
            if interpolated and (not missing(row["knee_raw_deg"]) or missing(row["knee_filled_deg"])):
                raise ValueError("Interpolation requires missing raw and available filled value")
            if not interpolated and row["knee_filled_deg"] != row["knee_raw_deg"]:
                raise ValueError("Unflagged interpolation")
            if not detected and any(not missing(row[k]) for k in (
                "left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg")):
                raise ValueError("Undetected pose cannot have observed joint angles")
        else:
            rep_id = integer(row["rep_id"], "rep_id")
            if rep_id < 1 or rep_id in ids:
                raise ValueError("Rep IDs must be positive and unique")
            ids.add(rep_id)
            start, end = (integer(row[k], k) for k in ("start_frame", "end_frame"))
            if start < previous_end or end <= start:
                raise ValueError("Rep intervals must be ordered and non-overlapping")
            previous_end = end
            start_s, end_s, duration = (number(row[k], k) for k in ("start_s", "end_s", "duration_s"))
            if start_s < 0 or end_s <= start_s or not math.isclose(end_s - start_s, duration, abs_tol=1e-7):
                raise ValueError("Inconsistent repetition times")
            boolean(row["complete"], "complete")
            if row["validity"] not in {"unverified", "valid", "invalid", "not_applicable"}:
                raise ValueError("Unknown validity state")
            if not row["boundary_source"]:
                raise ValueError("Boundary provenance is required")
            for name in ("knee_rom_raw_cycle_deg", "hip_rom_raw_cycle_deg"):
                value = number(row[name], name, optional=True)
                if value is not None and not 0 <= value <= 180:
                    raise ValueError("Invalid ROM")
            for name in ("knee_valid_fraction", "hip_valid_fraction", "knee_interpolated_fraction"):
                if not 0 <= number(row[name], name) <= 1:
                    raise ValueError("Fractions must be within [0,1]")
