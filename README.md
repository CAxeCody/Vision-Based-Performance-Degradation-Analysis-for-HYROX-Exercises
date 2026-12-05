# HYROX Shared Vision Pipeline

**Action quality assessment (AQA).** [Start with the reproducible Wall Ball example and lunge adapter guide](docs/AQA_HANDOFF.md). It runs on the frame and repetition tables shipped with this repository. The [sample results](results/wall_ball_aqa/) include the per-rep measurements, the quality and pace plot, and the exact feedback shown in the demo.

**Latest Wall Ball code and results:** [Wall Ball v3 snapshot](results/latest_wall_ball/README.md)
includes the current MLP checkpoint, labeled features, training results, per-rep
predictions and the latest English-scoreboard/skeleton video.

A shared computer vision pipeline for a three-person CIS 5810 project:
input video -> MediaPipe -> raw pose cache -> pixel-space geometry and signal
processing -> feature extraction -> exercise segmentation -> structured outputs.

**Wall Ball and a conservative Sandbag Lunge baseline are implemented.**
Burpee Broad Jumps remain planned.

Independent Direct and Residual TCN experiments are available for offline pose
recovery. Direct TCN underperforms linear interpolation; Residual TCN improves
long-gap angle errors but worsens short gaps and does not improve overall JPE.
Neither model is enabled in production. See the
[Residual TCN validation report](docs/RESIDUAL_TCN_VALIDATION.md).

An optional [Wall Ball validity evidence framework](docs/WALL_BALL_VALIDITY.md)
exports pose proxies and tri-state checks separately from candidate counting.
An optional [ball tracking baseline](docs/WALL_BALL_TRACKING.md) exports image
candidates and uncertain contact evidence. A separate downstream AQA module compares
observable changes within each reviewed camera view.

The [Phase 4C detection audit](docs/BALL_DETECTION_EVALUATION.md) provides blind
human annotation and frozen Template/CSRT/shape-method evaluation; real accuracy
metrics await human labels.
[Camera viewpoint correction](docs/CAMERA_VIEWPOINT_EXPERIMENT_PLAN.md)
is a separate experiment plan only.

## Wall Ball depth assessment

Wall Ball has an optional
[integrated depth/manual/ball assessment](docs/WALL_BALL_INTEGRATION.md).
It joins the semantic depth MLP, attributed human corrections, and ball evidence
to unchanged Rep IDs. Yellow means acceptable-borderline depth; unavailable
evidence is Unverified. Project height-return validity and strict contact evidence
are reported separately. Shared outputs, segmentation, and the default CLI stay
unchanged.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_assessment.py --video data/wall_ball1.mp4 --depth-checkpoint results/latest_wall_ball/model/semantic_mlp_seed5810_final.pt --view-reviewed
```

Use `--view-reviewed` only after checking the view and target-person identity.
The current checkpoint is included in the latest result snapshot; Torch is
required for MLP inference (see `requirements-validity.txt`).

Without ball or review evidence, target validity stays Unverified. Add
`--evidence-reviews`, `--ball-run`, or `--tracking-annotations` as described in the
integration guide. Overall AQA is not implemented by this entry point.

For a video with an upper-right time/Rep/green-yellow-red depth scoreboard, add
`--overlay-video`, or use `src/render_wall_ball_video.py` on an existing assessment.
See [video overlay instructions](docs/WALL_BALL_VIDEO_OVERLAY.md).
Human corrections are included in the displayed depth counts; these are not
full-valid-rep counts.

The current optional classifier is [Depth MLP v3](docs/DEPTH_MLP_V3.md):
147 training reps, adding 17 user-confirmed greens from 35da856 while excluding
four mixed-person pose samples. Both 259838 and the retained 35da856 samples
are now training data, not independent tests. 259838 has 8 green, 4 yellow,
and 1 red labels.

Older display renders are archived locally; the regular video output folder keeps
only the latest English-panel-and-skeleton render for this clip.

An optional [lunge depth MLP and temporal assessment path](docs/SANDBAG_LUNGES.md)
now prepares reviewed labels, trains a small model, and exports experimental depth
and movement-time features. A [yellow/green pilot](results/latest_lunge/README.md)
is now trained on 24 samples, including only one usable yellow; it has no red class
and no independent yellow evaluation. Missing evidence/checkpoints produce Unverified.
See the [unified lunge guide](docs/SANDBAG_LUNGES.md) for the current file map and commands.

## Setup and execution

Use Python 3.10 or 3.11. The existing Wall Ball environment is `.venv-phase1`.
Cody's existing lunge environment is `.venv-hyrox`.
New contributors can create `.venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the complete Wall Ball pipeline from the repository root:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_shared_pipeline.py --video data/wall_ball1.mp4 --exercise wall_ball
```

Use your own video path if the local sample is unavailable. For a newly created
environment, replace `.venv-phase1` with `.venv` in these commands.

The pipeline reuses a matching cache and runs MediaPipe only on a cache miss.
Alternatively, replace `--video` with `--pose-cache <raw-cache.npz>` to avoid
inference entirely. No historical CSV, Archive input, or `--segment` flag is needed.

### Sandbag Lunge baseline

Run the walking-lunge baseline with Cody's existing environment:

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/run_shared_pipeline.py --video data/sandbag_lunges/sl1.mp4 --exercise sandbag_lunge
```

One single-leg descent/recovery counts as one repetition. Both legs must have
usable knee evidence; front-view projection and occlusion can cause substantial
undercounting.

See [the baseline definition and limitations](docs/SANDBAG_LUNGES.md).
Detected complete cycles do not establish knee-ground contact or competition
validity.

### Output directories and tests

Each shared pipeline run creates `outputs/runs/<video_id>/<run_id>/`.
Use `--output-root results/wall_ball` to retain a curated run.
Existing videos, caches, and run artifacts are not overwritten.

Run tests with your existing project interpreter:

```powershell
.\.venv-phase1\Scripts\python.exe -B -m pytest
```

For Cody's environment:

```powershell
.\.venv-hyrox\Scripts\python.exe -B -m pytest
```

`pytest.ini` collects only `tests/`; temporary files go to `outputs/test_tmp/`.
Tests requiring the local Wall Ball cache explicitly skip when it is absent.
Other tests use synthetic data.

`--exercise` recognizes all three exercise names, but rejects unimplemented
modules before reading a video or running inference.

## Layout and outputs

```text
src/run_shared_pipeline.py   Shared video/cache analysis CLI
src/hyrox/                  Common utilities, contracts, and exercise modules
tests/                      Shared, exercise, interface, and cache tests
data/                       Local original videos, excluded from Git
results/                    Curated results and published model snapshots
outputs/                    Raw pose caches and regenerable runs, excluded from Git
docs/                       Developer documentation and experiment records
archive/                    Historical experiments; never production inputs
```

Common outputs are `frames.csv`, `repetitions.csv`, `events.json`,
`reliability.json`, and `manifest.json`.

Wall Ball adds `wall_ball_frames.csv` and `wall_ball_repetitions.csv`.
Lunges add `sandbag_lunge_frames.csv` and `sandbag_lunge_repetitions.csv`.

Raw visibility, missing observations, and interpolation flags are preserved.
Joint angles use pixel coordinates. In the shared baseline outputs, candidate
repetitions remain `unverified`; Wall Ball target contact is `NOT_CHECKED`.
Optional Wall Ball assessment exports its separate evidence and decision tables
without changing these common fields.

The manifest references the separate raw-pose NPZ cache and its SHA-256.

- [Exercise modules, data contracts, and future extensions](docs/EXERCISE_MODULES.md)
- [Sandbag Lunge baseline](docs/SANDBAG_LUNGES.md)
- [Phase 3A data preparation, masking, and non-learning baselines](docs/PHASE3A_DATA_AND_BASELINES.md)
- [Phase 3A synthetic results and regression checks](docs/PHASE3A_VALIDATION.md)
- [Phase 3B-1 Fit3D acquisition, local preparation and validation status](docs/PHASE3B1_FIT3D.md)
- [Phase 3B-1 Penn Action real-data integration and tensor preparation](docs/PENN_ACTION_INTEGRATION.md)
- [Phase 3B-2 independent TCN experiment and reproduction](docs/TCN_EXPERIMENT.md)
- [Phase 3B-2 measured TCN results and limitations](docs/TCN_VALIDATION.md)
- [Residual TCN diagnosis, contracts and reproducible experiment](docs/RESIDUAL_TCN_EXPERIMENT.md)
- [Cleanup, backup, and validation record](docs/CLEANUP_REPORT.md)
- [Historical Phase 1/2 documentation](archive/phase1_2/docs/)

Contributors add an exercise module, tests, and a registry entry. Pose estimation,
caching, geometry, signals, common features, schemas, and exports are shared.

Historical artifacts retain their original language and content for provenance.
Their original paths are mapped in `archive/provenance/relocation_map.csv`.

## Phase 3A: independent synthetic baseline experiment

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_refinement_baselines.py --synthetic
```

This explicit synthetic demo tests eight-joint data adapters, fixed missingness
plans, raw/full-linear/bounded interpolation and recovery/angle metrics.
It neither downloads datasets nor trains a model.

The production pipeline is unchanged and refinement remains disabled.
Real-data accuracy and downstream benefit are not established by synthetic
results; see the Phase 3A guide for local data ingestion.

## Phase 3B-1: real dataset preparation

Penn Action is the available primary dataset for the documented refinement
experiment; Fit3D is an optional adapter.

Run the real-data preparation workflow with:

```powershell
.\.venv-phase1\Scripts\python.exe -m pip install -r requirements-refinement.txt
.\.venv-phase1\Scripts\python.exe -B src/prepare_penn_action.py --root data/Penn_Action
```

See the [Penn Action guide](docs/PENN_ACTION_INTEGRATION.md) for clip-group splits,
unknown FPS/subject limitations, real baselines and optional PyTorch tensors.
Data and derived artifacts remain local under ignored `data/` and `outputs/`.
The preparation command does not train a model.

The completed Penn Action preparation run is documented in
[real-data validation results](docs/PENN_ACTION_VALIDATION.md).
Separate Direct and Residual TCN training experiments are documented in the
linked experiment reports.

For the optional Fit3D adapter:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/prepare_fit3d.py --root data/fit3d
```

This inventories an authorized local training release. The documented experiment
does not include local Fit3D data or real-data baseline metrics for Fit3D.
The [Fit3D guide](docs/PHASE3B1_FIT3D.md) lists manual acquisition requirements
and the explicit selection/review process for native camera projection,
RGB overlays, subject-disjoint splits and temporal windows.

Nothing is downloaded automatically. No model has been trained on Fit3D in this
workflow; the separate Penn Action TCN experiment is documented above.
