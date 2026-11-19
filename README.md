# HYROX Shared Vision Pipeline

A shared computer vision pipeline for a three-person CIS 5810 project:
input video -> MediaPipe -> raw pose cache -> pixel-space geometry and signal
processing -> feature extraction -> exercise segmentation -> structured outputs.

**Wall Ball and a conservative Sandbag Lunge baseline are implemented.** Burpee Broad
Jumps are planned. Learning-based refinement, ball detection, Valid/No Rep
classification, and AQA are not implemented.

An optional [lunge depth MLP and temporal assessment path](docs/LUNGE_DEPTH_MLP.md)
now prepares reviewed labels, trains a small model, and exports experimental depth
and movement-time features. A [yellow/green pilot](results/latest_lunge_binary/README.md)
is now trained on 24 samples, including only one usable yellow; it has no red class
and no independent yellow evaluation. Missing evidence/checkpoints produce Unverified. For a branch-aware overview of
the team's additional Wall Ball work, see [current capabilities](docs/CURRENT_CAPABILITIES_20261119.md).

## Setup and execution

Use Python 3.10 or 3.11. The existing local environment is `.venv-phase1`.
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

Run the walking-lunge baseline with Cody's existing environment:

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/run_shared_pipeline.py --video data/sandbag_lunges/sl1.mp4 --exercise sandbag_lunge
```

One single-leg descent/recovery counts as one repetition. Both legs must have
usable knee evidence; front-view projection and occlusion can cause substantial
undercounting. See [the baseline definition and limitations](docs/SANDBAG_LUNGES.md).

Each run creates `outputs/runs/<video_id>/<run_id>/`. Use
`--output-root results/wall_ball` to retain a curated run. Existing videos,
caches, and run artifacts are never overwritten.

```powershell
.\.venv-phase1\Scripts\python.exe -B -m pytest
```

`pytest.ini` collects only `tests/`; temporary files go to `outputs/test_tmp/`.
Tests requiring the local Wall Ball cache explicitly skip when it is absent.
Other tests use synthetic data. `--exercise` recognizes all three exercise names
but rejects unimplemented modules before reading a video or running inference.

## Layout and outputs

```text
src/run_shared_pipeline.py   Single production CLI
src/hyrox/                  Common utilities, contracts, and exercise modules
tests/                      Shared, Wall Ball, interface, and cache tests
data/                       Local original videos, excluded from Git
results/                    Curated production results
outputs/                    Raw pose caches and regenerable runs, excluded from Git
docs/                       Current developer documentation and cleanup record
archive/                    Historical experiments; never production inputs
```

Common outputs are `frames.csv`, `repetitions.csv`, `events.json`,
`reliability.json`, and `manifest.json`. Wall Ball adds `wall_ball_frames.csv`
and `wall_ball_repetitions.csv`. Lunges add `sandbag_lunge_frames.csv` and
`sandbag_lunge_repetitions.csv`. Raw visibility, missing observations, and
interpolation flags are preserved. Joint angles use pixel coordinates. All
candidate repetitions remain `unverified`; target contact is `NOT_CHECKED`.
The manifest references the separate raw-pose NPZ cache and its SHA-256.

- [Exercise modules, data contracts, and future extensions](docs/EXERCISE_MODULES.md)
- [Cleanup, backup, and validation record](docs/CLEANUP_REPORT.md)
- [Historical Phase 1/2 documentation](archive/phase1_2/docs/)

Contributors add an exercise module, tests, and a registry entry. Pose estimation,
caching, geometry, signals, common features, schemas, and exports are shared.
Historical artifacts retain their original language and content for provenance.
Their original paths are mapped in `archive/provenance/relocation_map.csv`.
