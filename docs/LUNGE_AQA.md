# Sandbag Lunge AQA

This optional downstream module produces **descriptive quality-review evidence**:
depth labels, within-view/same-front-leg timing and motion comparisons, early/late
changes, and left/right summaries. It does not train an overall quality model or
assign an expert score. Existing segmentation, raw caches, and validity are unchanged.

## Shared engine and lunge adapter

`src/hyrox/aqa/core.py` and `__init__.py` are reused unchanged from Tianyue's
`origin/codex/wall-ball-aqa` commit `20a659b254c74f0fcebc9fba115a5be0b38208cc`.
That branch was not merged wholesale. The new `sandbag_lunge.py` adapter supplies
lunge features and groups; no Wall Ball quality rules or weights are applied to lunges.

Measurements are cycle, descent and ascent duration; leading-knee 95th–5th
percentile range; and leading-side torso-lean 90th–10th percentile excursion.
Ranges use observed pixel-space geometry. Shape metrics require ≥80% coverage,
no missing run longer than 0.10 s (one-frame allowance at low FPS), and agreement
between observed range and smoothing windows 0.17/0.23/0.33 s. Interpolated event
neighborhoods, ambiguous leading legs, review exclusions and unreviewed views are
ineligible for comparisons. Depth retains the existing classifier's abstentions.

The first three eligible cycles with the **same front leg and reviewed view**
provide descriptive references, not examples of ideal technique. Each subsequent
value is compared with the reference median. The review tolerance is the maximum
of an engineering floor, a relative floor, and `3 × 1.4826 × reference MAD`.
Time floors are max(0.10 s, 2/FPS), relative floor 20%; knee-range floors 8°/15%;
torso-excursion floors 5°/25%. These are transparent review settings, **not
validated pass/fail limits**. Reference rows are not evaluated against themselves.

Early/late comparisons require six eligible, stable samples per metric/group:
first three versus last three, without overlap. Left/right medians require at
least three eligible, stable cycles on each side. Unknown/zero-denominator changes
remain unavailable. Previous detected bottoms are not assumed to be consecutive
true repetitions. Camera cuts must be split into separate review groups.

## Run

Activate a working Python 3.10/3.11 environment and install `requirements-aqa.txt`.
The original `.venv-hyrox` currently points to the old G: Anaconda installation;
this implementation was checked using `D:\Anaconda3\envs\opencv\python.exe`.
No change to the old environment is necessary to read frozen exports.

```powershell
python src/run_lunge_aqa.py --analysis-dir results/latest_lunge/example
```

Without an attributed view review, comparisons remain unverified. The first run
exports `review_template.json`. Review the athlete/view and all frames relevant
to comparison; fill `reviewer`, set `view_reviewed` appropriately, and mark wrong
poses in `exclusions`. Group Rep IDs by continuous comparable view. Keep the
video hash and source run ID unchanged. Then run:

```powershell
python src/run_lunge_aqa.py --analysis-dir results/latest_lunge/example --review-config <review.json> --video data/sandbag_lunges/sl1.mp4
```

Outputs are exclusively created under `outputs/lunge_aqa/<video_id>/<new_run>/`:

| File | Purpose |
|---|---|
| `assessment.json` | Per-cycle measurements, eligibility, references, trends and limitations |
| `findings.csv` | Metric-level review/reference/unverified decisions and evidence intervals |
| `feedback.txt`, `report.html` | Readable feedback and local report |
| `quality_trends.png` | Timing and knee range by accepted cycle, colored by front leg |
| `review_template.json`, `review_config.json` | Blank review and supplied review provenance |
| `dataset_inventory.json` | Physical video files, unique hashes, annotations and model split counts |
| `annotated.mp4`, `preview.png`, `render_manifest.json` | Optional shared display plus AQA feedback |
| `lunge_depth_assessment.csv` | Render input with AQA evidence gates applied; original is unchanged |
| `aqa_manifest.json` | Source/code hashes, review hash and processing provenance |

Full-cycle AQA feedback appears only after `end_frame`. Rendering remains offline:
the existing depth classifier itself uses a centered context window. Original
audio is not preserved. Dimensions, FPS and frame count are preserved.

## Current evidence and limitations

The local inventory is **15 unique videos, 66 annotation records, 58 complete
manual events**. The fixed depth snapshot has 29 eligible samples: 24 training,
two validation, three test; holdouts contain only green. These are different
units and are not interchangeable. No new labeled AQA training set is claimed.
Frames, overlapping windows and repeated runs must not be counted as independent
videos or labeled repetitions.

The curated sl1 AQA demonstration inherits its existing source view review and
contains only two accepted cycles (one per side). It correctly reports insufficient
comparison evidence; it cannot illustrate a measured early/late degradation trend.
The earlier five-clip detector evaluation is unchanged (10/18 complete events
matched); the MLP/AQA stage does not recover its missed repetitions.

Behavioral tests exercise known synthetic timing changes, same-leg grouping,
camera groups, missingness, identity mismatches, excluded poses and abstention.
They are software checks, not independent AQA accuracy measurements. Human issue
labels and longer comparable clips are needed to validate review accuracy.
