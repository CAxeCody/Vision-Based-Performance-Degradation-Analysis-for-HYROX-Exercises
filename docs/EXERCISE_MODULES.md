# Exercise modules and future extensions

Only Wall Ball is currently assigned/implemented. The other contributors' chosen
exercises are still undecided; Lunge/Burpee names below are integration examples.
Phase 3A's [independent baseline package](PHASE3A_DATA_AND_BASELINES.md) supplies
data/provenance contracts but does not enable production pose refinement.

## Production data flow

```text
Video -> get_pose (MediaPipe on a cache miss, cached data on a hit)
or explicit raw pose cache -> load_pose_cache
    -> optional future PoseTransform seam (the CLI currently uses raw poses)
    -> common frame_features: pixel geometry, missingness, bounded fill, smoothing
    -> exercise.analyze: exercise-specific features, events, and segmentation
    -> common summarize_repetitions: [start,end) intervals and observed-angle ROM
    -> common/supplement validation -> a new output directory
```

## Minimal module contract

`src/hyrox/contracts.py` defines `Options`, `ExerciseResult`, `Supplement`, and
`ExerciseModule`. A module exports `NAME` and `analyze(pose, frames, options)`.
It does not read historical CSVs, invoke MediaPipe, or write pipeline outputs.
Those responsibilities belong to the shared pipeline.

The following skeleton illustrates the contract. Sandbag Lunges now have a real
implementation in `src/hyrox/exercises/sandbag_lunge.py`; see
`SANDBAG_LUNGES.md` for its detector and limitations:

```python
from hyrox.contracts import ExerciseResult

NAME = "sandbag_lunge"

def segment_repetitions(pose, frames, options):
    # Implement an actual exercise detector rather than hardcoded intervals.
    # Return list[dict], each containing at least:
    # rep_id: a positive integer, unique within the video
    # start_frame/end_frame: zero-based, ordered, non-overlapping [start,end)
    # complete: 0 or 1
    raise NotImplementedError("Implement and validate lunge segmentation")

def analyze(pose, frames, options):
    boundaries = segment_repetitions(pose, frames, options)
    return ExerciseResult(
        boundaries=boundaries,
        events={},          # Custom events; squat bottoms are not mandatory.
        supplements=[],    # Optional frame-level and repetition-level tables.
        parameters={},     # Record detector configuration.
    )
```

After implementing and testing the detector, register it in `MODULES` inside
`src/hyrox/exercises/__init__.py`:

```python
"sandbag_lunge": "hyrox.exercises.sandbag_lunge",
```

Then run:

```powershell
.\.venv-phase1\Scripts\python.exe src/run_shared_pipeline.py --video data/lunge.mp4 --exercise sandbag_lunge
```

Burpee Broad Jumps follow the same pattern with `burpee_broad_jump.py` and
`burpee_broad_jump`. Wall Ball and Sandbag Lunges are implemented. Burpee Broad
Jumps remain an unimplemented schema identifier. Interface fixtures in tests
are not real detectors.

## Shared and exercise-specific responsibilities

Reuse `pose.py`, `geometry.py`, `signals.py`, `features.py`, `schemas.py`,
`exports.py`, `contracts.py`, and `pipeline.py`. No changes to MediaPipe or
low-level geometry are needed. Common knee/hip measurements do not require every
exercise to use knee-angle segmentation.

Implement the exercise's repetition definition, events, detector, additional
features, and reliability measures. Examples include leading-leg events for
lunges and ground/takeoff/landing phases for burpees. Wall Ball rules stay in
`exercises/wall_ball.py`.

The common CSV schema remains v1.0 in `schemas.py`. Add exercise-specific columns
through `Supplement(filename, level, fields, rows, validator)`, not by modifying
the common CSV tables:

- `level` is `frames` or `repetitions`, with one row per common frame or accepted rep.
- Frame supplements join on the four identity fields and `frame_index`; rep
  supplements use the identity fields and `rep_id`.
- `fields` contains every column in order. The validator checks feature types,
  units, missing values, and ranges.
- The shared pipeline checks unique filenames, matching identities, and complete keys.
- Store one-to-many events in `ExerciseResult.events` rather than forcing them
  into a one-row-per-repetition table.

See `wall_ball.analyze` and `tests/test_pipeline.py`. Synthetic interface tests
demonstrate integration without requiring squat-bottom or extension events.
Contributors add their module and tests, update the registry, and document their
features. The three existing exercise identifiers require no common-schema edits.

## Coordinates, missing values, and reliability

- The cache retains `[frame,33,4]`: normalized x/y, model z, and raw visibility.
- Production 2D angles and lengths use pixel coordinates. Model z is not metric depth.
- Missing observations remain NaN in memory and empty in CSV, never zero-filled.
- Only short internal gaps are filled; raw observations and `knee_interpolated`
  distinguish measured values from interpolation.
- MediaPipe's internal landmark smoothing is enabled. Here, raw means its output
  before additional correction by this project.
- `knee_rom_raw_cycle_deg` describes angles in the selected analysis branch before
  project-level interpolation/smoothing. The original model cache remains separate.
- Viewpoint, occlusion, and camera cuts affect measurements. Timestamps currently
  assume constant FPS.

## Learning-based refinement seam

`pipeline.analyze_pose(..., pose_transform=..., transform_id=...)` sits between
raw poses and feature extraction. The callable receives copies of the raw arrays
and returns a PoseData with matching layout, coordinates, and timing. The manifest
records the branch ID; downstream feature extraction and segmentation are shared.
No model, training code, or refined CLI mode is implemented.

The current contract permits corrections to observed coordinates while protecting
raw visibility and missingness masks. Before predicting unobserved joints, add
prediction provenance/masks and a versioned schema so predictions cannot be
mistaken for observations. A future direct joint-angle model would fit after
geometry and before signal processing, with the same branch/provenance policy.
No angle-refinement algorithm is currently implemented.

## Validity detection seam

Add evidence assessment after exercise-specific event/feature aggregation and
before export. Record squat depth, full extension, and ball target contact with
separate reliability measures before deriving Valid, No Rep, or Unverified.
The current common schema stores `valid`, `invalid`, or `unverified`; `invalid`
corresponds to No Rep. Current production outputs are always `unverified`.

Wall Ball already exports a 2D depth proxy, knee-extension events, phase durations,
and per-feature coverage. `target_hit=NOT_CHECKED`. Wrist elevation is not evidence
of target contact, and a complete candidate cycle does not establish validity.
Ball detection, validity classification, learning models, and AQA are not implemented.
