# Lightweight shared HYROX pipeline (Phase 1)

Phase 2 now adds Wall Ball automatic segmentation and multi-feature extraction:
see [PHASE2_WALL_BALL.md](PHASE2_WALL_BALL.md) for measured comparisons, tests,
and usage. Run `python src/run_shared_pipeline.py --video data/wall_ball1.mp4
--exercise wall_ball --segment` for analysis, or `python src/run_wall_ball.py`
for cache-only validation with plots. The remainder below documents the Phase 1
foundation; frame-only/imported-boundary behavior remains available.

All original scripts in `src/` and all original `results/` files remain reference
artifacts. The new entry point does not execute those scripts or write there.
No AQA, exercise-validity classifier, learned refinement, or new exercise
segmentation is included in this phase.

## Structure

```text
requirements.txt                 pinned direct dependencies
src/run_shared_pipeline.py       CLI entry point
src/hyrox/
  pose.py                       raw MediaPipe cache and provenance
  geometry.py                   visibility-aware pixel-coordinate joint angles
  signals.py                    bounded interpolation and gap-aware smoothing
  schemas.py                    versioned frame/rep columns and validators
  exports.py                    UTF-8 CSV/JSON; refuse existing filenames
  features.py                   common bilateral knee/hip features and summaries
tests/test_shared.py             geometry, missing data, cache, schema/export tests
outputs/pose_cache/              reusable raw landmark NPZ files (ignored)
outputs/shared/<video>/<run>/    new analysis results (ignored)
phase1_checks/                  local test artifacts and reference hashes (ignored)
```

## Setup and run (PowerShell, from repository root)

Use Python 3.10 or 3.11; 3.11 is recommended. MediaPipe is pinned to the legacy
`mp.solutions.pose` API used by the reference scripts. Python 3.13 is unsuitable
for this pinned environment. `opencv-contrib-python` provides `cv2`; do not also
install a second OpenCV wheel. Direct dependencies are pinned; this is not a
complete transitive lockfile.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q

# Frame export only; repetition CSV contains its header and no fabricated reps.
.\.venv\Scripts\python.exe src/run_shared_pipeline.py --video data/wall_ball1.mp4 --exercise wall_ball

# Reuse existing Wall Ball boundaries, read-only, in a separate verification run.
.\.venv\Scripts\python.exe src/run_shared_pipeline.py --video data/wall_ball1.mp4 --exercise wall_ball --boundaries results/rep_boundaries_v2.csv --output-root outputs/phase1_validation
```

Each run creates a new directory with `frames.csv`, `repetitions.csv`,
`manifest.json`, and `angle_correction.json`. With unchanged video and inference
settings, subsequent runs reuse the pose cache, including across exercise labels.
Changing visibility or interpolation settings does not require new inference.
Changing video bytes, inference settings, MediaPipe/OpenCV version, or cache
format changes the cache key. To force fresh inference, select another
`--cache-dir`. No cache overwrite option is provided.

Timestamps currently assume constant frame rate and use `frame_index / fps`.
Variable-frame-rate recordings need explicit timestamp support or conversion
before using this pipeline. Model z is preserved but is not used as metric depth.

## CSV contract v1.0

Authoritative ordered columns and executable validation live in `schemas.py`.
Tables contain one run/video/exercise identity; combine multiple runs only after
validating each separately. Every row begins with:

| Column | Meaning |
|---|---|
| schema_version | `1.0` |
| run_id | unique processing run |
| video_id | first 16 characters of video SHA-256; full hash in manifest |
| exercise | `wall_ball`, `sandbag_lunge`, or `burpee_broad_jump` |

Frame CSV has one row per decoded source frame, including failed detections:

| Columns | Meaning |
|---|---|
| frame_index, timestamp_s | consecutive zero-based frame and time in seconds |
| pose_detected | 0/1: MediaPipe returned a pose, not a quality guarantee |
| selected_side | left/right; fixed per video by knee coverage; left wins ties |
| left_knee_deg, right_knee_deg, left_hip_deg, right_hip_deg | raw pixel-space angles after visibility filtering |
| knee_raw_deg | selected side's observed knee angle |
| knee_filled_deg | short internal gaps filled; raw observations unchanged |
| knee_smoothed_deg | Savitzky-Golay on each finite run, clipped to [0,180] |
| knee_interpolated | 0/1: this frame's missing knee sample was filled |

Empty numeric CSV fields mean unavailable; zero is a real measurement. Never
export literal NaN/Infinity. Angles are in degrees. Pose-detection, measurement
validity, and interpolation are separate concepts: a detected pose can still have
unreliable joints, and an undetected frame may have an explicitly flagged filled
knee sample. The interpolation flag describes the pre-smoothing sample; nearby
smoothed samples can also depend on filled values within their smoothing window.

Defaults: visibility >=0.5 for every required landmark, interpolate internal gaps
of at most `floor(0.15 * fps)` frames, smoothing window about 0.33 seconds. Never
extrapolate leading/trailing gaps or smooth across unfilled gaps. Raw coordinates
and visibility are never interpolated or filtered in the cache.

Repetition CSV uses generic intervals rather than mandatory squat events:

| Columns | Meaning |
|---|---|
| rep_id | positive unique ID within run |
| start_frame, end_frame | `[start,end)` source-frame interval; end may equal frame count |
| start_s, end_s, duration_s | seconds; duration equals end minus start |
| boundary_source | provenance of imported/detected boundaries |
| complete | 0/1; imported CSV defaults to 0 (not established) when absent |
| validity | `unverified`, `valid`, `invalid`, `not_applicable`; current summaries always unverified |
| selected_side | same side as frame features |
| knee_rom_raw_cycle_deg, hip_rom_raw_cycle_deg | max-min of observed, unfilled values over `[start,end)`; at least two valid samples |
| knee_valid_fraction, hip_valid_fraction | fraction of cycle frames with observed valid angle |
| knee_interpolated_fraction | fraction of cycle knee samples filled |

Intervals must be ordered and non-overlapping; gaps are allowed. No padding or
renumbering is performed. `summarize_repetitions` checks bounds against decoded
frames, while `validate_rows` validates each standalone table's shape, types,
identity, ranges, timestamps, and interval consistency. JSON manifest records the
boundary file hash, inference/configuration versions, source hash, and source-code
hashes. CSVs do not claim imported boundaries remain optimal after angle correction.

## Reading the pose cache

```python
from hyrox.pose import load_pose_cache

pose = load_pose_cache("outputs/pose_cache/pose-<key>.npz")
# shape [N,33,4]: normalized x, normalized y, model z, visibility
landmarks = pose.landmarks
names = pose.metadata["landmark_names"]
detected = pose.detected
```

All 33 landmarks are retained as float64, including low-visibility coordinates.
Undetected frames contain NaNs, with a separate detection mask. NPZ metadata
contains dimensions, FPS, decoded count, names, source checksum, and configuration.
Only trusted local caches should be used; provenance checks prevent accidental
reuse but are not an authentication mechanism.

## Building exercise-specific modules

Create `src/hyrox/exercises/sandbag_lunge.py` or
`src/hyrox/exercises/burpee_broad_jump.py` when segmentation work starts. These
modules should receive cached pose/common frame features and return boundaries:

```python
def segment_repetitions(pose, frames, config):
    # Implement and validate exercise-specific events here.
    # Return source-frame intervals; do not rerun MediaPipe.
    return [dict(rep_id=1, start_frame=35, end_frame=91, complete=1)]
```

The example numbers illustrate the interface only. Feed actual intervals into
`summarize_repetitions(frames, boundaries, fps, boundary_source)` and export with
`write_csv(path, rows, "repetitions")`. Alternatively, export a boundary CSV with
`rep_id,start_frame,end_frame,complete` and pass `--boundaries` to the CLI. The
legacy `rep` column is also accepted. Wall Ball bottom/extension columns are not
required and are not silently treated as generic events.

Agree as a team whether one lunge step or a left/right pair is one repetition,
and how one burpee is associated with a jump. Store named events and extra
exercise features in separate keyed tables (`run_id,video_id,rep_id`), with their
own documented schema, rather than adding unvalidated columns to the strict
common CSV. Additional joints can use `landmark_angle` with indices from the
cached landmark names. Any added interpolated feature needs its own flag.

## Numerical differences from the reference

The original scripts calculate angles directly on `(x_norm,y_norm)`. The shared
pipeline first uses `(x_norm * width, y_norm * height)`, preserving image geometry.
For a 200x100 image, the normalized vectors `(1,1)` and `(1,-1)` enclose 90 degrees
under the old calculation but 53.130102 degrees in pixel space. Square images
have no angle difference from this correction.

Every run writes `angle_correction.json`: paired-frame counts, signed mean delta,
mean absolute delta, and maximum absolute delta, for both knees and hips. Both
calculations use exactly the same cached landmarks and visibility threshold,
isolating the coordinate correction from model variability and smoothing changes.
Positive delta means corrected angle is larger. No paired frames yields JSON null.

The new bounded interpolation, gap-aware smoothing, and clipping can cause
additional differences from the legacy unbounded interpolation. Raw-cycle ROM
also differs by definition from v2's smoothed event-based ROM. Reusing original
boundaries provides a comparison scaffold, not a revalidated segmentation result;
existing thresholds should be reconsidered before running new segmentation.

See `PHASE1_VALIDATION.md` for measured differences on the supplied Wall Ball clip.
