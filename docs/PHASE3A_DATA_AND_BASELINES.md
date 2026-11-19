# Phase 3A: Data preparation and non-learning baselines

## Scope and verified status

This is an independent experiment package under `src/hyrox/refinement/`. It does
not change or enable refinement in the production pipeline. Wall Ball feature
extraction, segmentation, raw pose caching and default CLI behavior are unchanged.
No dataset is downloaded automatically; no TCN or other model is trained.

Implemented and tested with procedural/constructed data: canonical data IO,
explicit dataset adapters, camera projection, split checks, deterministic missing
joint masks, raw/full-linear/bounded baselines, recovery/angle evaluation, and a
future prediction contract. Real Fit3D/Penn Action file ingestion, camera/joint
alignment and improvement on real MediaPipe errors are NOT yet validated.

The demo's synthetic actors/views are identifiers for generated 2D curves. They
are not real people, calibrated cameras, motion capture, or downloaded recordings.

## Run the demo

Measured synthetic results and production regression checks are recorded in
[PHASE3A_VALIDATION.md](PHASE3A_VALIDATION.md).

From the repository root using the retained local environment:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_refinement_baselines.py --synthetic
.\.venv-phase1\Scripts\python.exe -B -m pytest
```

New contributors can use `.venv` instead after installing `requirements.txt`.
No new dependencies are required. A synthetic flag or local manifest is mandatory;
missing real data never silently triggers synthetic results.

Each execution creates a new `outputs/refinement_baselines/<UTC-run-id>/`:

| File | Meaning |
|---|---|
| `REPORT.md` | Conditional errors/coverage, explicitly labeled synthetic when applicable |
| `metrics.csv` | Per-case source IDs, missingness pattern/length, JPE, four angle MAEs and denominators |
| `summary_by_length.csv` | Count-weighted errors/coverage for each method and gap length |
| `summary_by_pattern.csv` | Additional breakdown by missing joint pattern and side |
| `mask_plans.json` | Fixed clip-local test intervals and sequence keys |
| `masked_inputs.npz` | Concealed coordinates, observation masks, original visibility and imposed masks |
| `predictions.npz` | Each case/method's coordinates, availability, imputation/correction masks and confidence |
| `dataset_manifest.json` | Generated only for the synthetic dataset; all train/val/test pairs |
| `data_inventory.json` | Input/reference metadata and coordinate hashes |
| `experiment.json`, `invocation.json` | Parameters, source-code hashes, input-manifest hashes, scope and no-training status |
| `event_evaluation.json` | `not_evaluated` when independent event labels are absent |

The synthetic dataset contains six synthetic actor IDs, two variants per actor,
240 frames each at 30 FPS. Splits are 3 actors train / 1 val / 2 test. Only the four
test sequences are scored: 4 patterns x 3 lengths x 2 sides x 4 sequences = 96
mask cases; three methods produce 288 metric rows. No learning uses train/val.

## Canonical data: `pose8.v1`

`PoseSequence` stores copied, read-only arrays:

```text
xy          [T,8,2] float pixels
visibility  [T,8] original source visibility in [0,1]; NaN if unavailable
observed    [T,8] bool, usable SOURCE observation/annotation, never a model fill
timestamps  [T] seconds, strictly increasing, CFR at metadata.fps
```

Joint order is fixed:

```text
left_shoulder, left_hip, left_knee, left_ankle,
right_shoulder, right_hip, right_knee, right_ankle
```

Required metadata: `dataset`, `video_id`, `athlete_id`, `action`, `recording_id`,
`view_id`, `width`, `height`, `fps`, `source_type`, `is_synthetic`. The identity
fields must be explicit; unknown subject IDs are rejected rather than invented.
`recording_id` identifies the original physical capture, shared across its views,
crops and augmentations. Use the same dataset/video identity for annotation and
MediaPipe versions of a clip, distinguishing their origin with `source_type`.

Supported source types are `ground_truth`, `mediapipe_prediction`,
`model_prediction`, `synthetic_annotation`, `synthetic_prediction`. Synthetic
sources require `is_synthetic=true`; real sources require false. A prediction is
never accepted as an independent evaluation target.

Each coordinate pair is finite or both NaN. A low-quality source point may retain
finite coordinates but have `observed=false`. Baselines and model input assembly
exclude it. `observed` describes trusted source availability: for projected MoCap
it does not claim image visibility. Projection alone leaves visibility unknown.

The baseline is frame based. Irregular timestamps are rejected; resample source
video and reference explicitly to a common timebase before converting, or retain
the native CFR and report gap_seconds. At 30 FPS, 5/10/20 frames are approximately
0.167/0.333/0.667 seconds; they have different durations at Fit3D's native rate.

Use `save_sequence`/`load_sequence` for compressed NPZ with `allow_pickle=False`.
Files are exclusively created and cannot overwrite existing data.

## Real data preparation

These are array adapters, not unverified parsers for an unknown dataset release.
They do not assert that a downloaded Fit3D archive has a particular native layout.
Verify authorization, release IDs, labels and joint/camera definitions first.

### Fit3D projected annotations (priority)

1. Obtain an authorized release from the [official resource](https://fit3d.imar.ro/).
   Keep restricted data outside Git. Inspect a small sample first.
2. Establish the native skeleton-to-canonical name mapping for the eight joints.
   Matching joint names do not guarantee matching anatomical centers.
3. If annotations are already projected, call `from_fit3d_projected(xy, names,
   metadata, valid=..., timestamps=...)` with PIXEL coordinates.
4. If using 3D annotations, first call `project_world_to_pixels(points, K, R, t)`.
   The implemented convention is `X_camera = R @ X_world + t`; length units of
   points and t must match. Points behind the camera remain unavailable.
5. Pass explicit OpenCV `distortion` coefficients only when projecting to the
   original distorted RGB. Match the selected camera model/image preprocessing;
   do not mix undistorted images with distorted projections.
6. Check overlays and synchronization on several frames before running experiments.
   No rendered/mocap confidence is invented; projection validity and image
   visibility are different concepts.

Example after parsing the actual release yourself:

```python
from hyrox.refinement.adapters import project_world_to_pixels, from_fit3d_projected
from hyrox.refinement.data import save_sequence

# native_names has explicit canonical aliases for the eight mapped joints.
# All IDs and camera values below come from the actual authorized sample.
xy, valid = project_world_to_pixels(world_joints, K, R_world_to_camera, t_world_to_camera)
reference = from_fit3d_projected(xy, native_names, metadata,
                               valid=valid, timestamps=timestamps)
save_sequence("fit3d_reference.npz", reference)
```

`metadata.source_type` must be `ground_truth`, with `is_synthetic=false`. If a
release provides only model-derived labels, do not relabel them as mocap truth.
Camera and annotation file hashes can be retained as additional metadata.

### MediaPipe inputs paired with a reference

Use the existing production `load_pose_cache` or `get_pose` once, then
`from_mediapipe(pose, metadata, min_visibility=0.5, timestamps=...)`.
The adapter reads the eight points without modifying the 33-point raw cache.
Low-visibility source coordinates/visibility survive, with observation validity
false. Metadata dimensions and FPS must match the original pose.
Set source_type to `mediapipe_prediction`; use the SAME identity/timeline as its
reference. Alignment mismatch is an error, not silently truncated or rescaled.

### Penn Action extension

`from_penn_action_labels(labels, metadata)` accepts prepared `x`, `y` and
`visibility` arrays of shape [T,13] in the official documented joint order, for
example after extracting fields with `scipy.io.loadmat`. It selects the eight
joints and conservatively evaluates only visible, finite annotations. Supply
explicit athlete/recording IDs, dimensions and FPS; clip IDs are not athlete IDs.
This adapter is tested on constructed arrays only, not a downloaded .mat release.

### Local paired manifest

```json
{
  "schema_version": "pose8_pairs.v1",
  "pairs": [
    {"input": "actorA_mediapipe.npz", "target": "actorA_reference.npz", "split": "train"},
    {"input": "actorB_mediapipe.npz", "target": "actorB_reference.npz", "split": "val"},
    {"input": "actorC_mediapipe.npz", "target": "actorC_reference.npz", "split": "test"}
  ]
}
```

Paths are relative to the manifest. Split before generating masks/windows. The
loader checks subject, original-recording and video groups across splits, validates
paired identities/timebases, and rejects duplicate sequence pairs. Source IDs must
already reflect shared physical captures; metadata checks cannot discover unknown
duplicate videos with dishonest or missing provenance.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_refinement_baselines.py --manifest data/prepared/manifest.json
```

The same-file input/target case is allowed for a clean-annotation missingness
benchmark (as in the synthetic demo). It does not establish correction of
MediaPipe estimation errors. For that claim, use separate real MediaPipe inputs
and independent reference annotations.

## Masking and comparison protocol

`make_plan` supports left/right `knee`, `hip`, `ankle`, or `leg` (hip+knee+ankle),
5/10/20-frame gaps by default, stable seeded random choices, or explicit start
indices. Intervals are [start,stop). Saved plans are bound to identity and frame
count and can be replayed with `--mask-plans <mask_plans.json>`.
Plan frame indices are clip-local; original timestamps and recording IDs survive.

Default sampled gaps have valid reference points and bracket endpoints. Explicit
`interior=False` allows edge stress tests. Fixed plans refer to held-out test
sequences only. Never select them using model results.

`apply_mask` copies the source, sets concealed xy to NaN and observation validity
false, preserves original visibility, and returns a separate imposed mask. It
does not smooth the full signal first. Dataset targets are evaluation-only.
Interpolation/model inference functions receive only the corrupted sequence.

- `raw`: no fill; unavailable points stay NaN.
- `linear`: fill complete internal gaps when both endpoints exist, with no 0.15 s
  cap, so all 5/10/20-frame cases can be compared fairly with a future TCN.
- `bounded`: reuse the exact shared `interpolate_short_gaps` with
  `floor(max_gap_s*fps)`; at 30 FPS the default .15 s permits four frames.

Both interpolation methods leave edge gaps missing and never extrapolate. They
do not smooth observed points or alter the raw sequence. Prediction confidence
is NaN because these baselines do not produce calibrated confidence.

For comparable joint-position metrics, this experiment applies the shared 1D
bounded kernel independently to x/y. Production currently applies that kernel
to knee angles before smoothing. These are different representations: the
coordinate baseline is not a reproduction of the entire production angle-signal
path. All three coordinate baselines use the same subsequent angle calculation.

This is joint-coordinate missingness, not a claim of realistic RGB occlusion.
Later RGB occlusion tests require rerunning pose estimation on masked images.

## Evaluation

`evaluate` uses only imposed missing points with valid independent reference
annotations. It returns recovery counts, coverage, conditional pixel JPE,
image-diagonal-normalized JPE, and left/right Knee/Hip Angle MAE with separate
eligibility/recovery denominators. Angles reuse the existing pixel-space geometry.
An angle is evaluated only when its reference triple is nondegenerate and at least
one member was concealed. Unrelated visible angles do not dilute the error.

No recovered samples means error=null/empty CSV, NOT zero. Coverage remains zero.
Conditional error alone must not be used to prefer a method that abstains more.
Aggregates weight errors by recovered sample counts, with failures retained in
coverage. They are descriptive micro-averages, not independent-sample confidence
intervals; real statistical analysis should group by actor/original recording.

There are no 3D positions or millimeter MPJPE in this phase. Event evaluation
returns an explicit not_evaluated status without human event truth. The
`evaluate_events(..., reference_events=..., scorer=...)` seam leaves event naming,
one-to-one matching tolerance and boundary semantics to a later supplied scorer.

## Phase 3B interface and production integration plan

`model_input(source,start,stop)` creates finite float32 [T,8,5] windows with
channels: x/y centered by image dimensions and divided by max(width,height),
input visibility, observed mask, and visibility-known mask. Missing coordinates
are tensor zeros WITH mask=0, never written back to source data. Hidden visibility
is suppressed in model input even though its original value is retained in data.
No target data, full-track smoothing, or GT-dependent root normalization is used.

`PoseRefiner` in `baselines.py` is the future callable protocol:

```text
corrupted PoseSequence -> RefinedPose
```

`RefinedPose` contains a read-only source reference, pixel xy, availability,
imputed mask, corrected-observation mask, separate prediction_confidence and
method/producer kind. Use `derived_pose(source, predicted_pixels, model_id,
"model", confidence)` to validate a future result. A model must invert its input
coordinate normalization before returning pixels. Reference labels belong only
in a separate training/evaluation path, never in the inference signature.

For future loss masks, use `hidden & target.observed`, keeping other natural
missing targets excluded. Generate windows within individual train sequences;
fit normalization/hyperparameters on train/val only. TCN training is not included.

Future batches can use input `[B,T,8,5]`, normalized reference xy `[B,T,8,2]`,
reference-valid masks `[B,T,8]`, and imposed-missing masks `[B,T,8]`. Normalize
targets with the SAME image-only transform, not target joint centers. Keep any
batch-padding mask separate from observation/prediction masks. Model inference
receives no reference tensor; return pixels and explicit output availability.

The existing production `pose_transform` deliberately rejects changed NaN masks,
and geometry filters on original visibility; filling coordinates alone cannot
activate predictions. `RefinedPose` is the necessary separate-data contract, not
a workaround that sets MediaPipe visibility to 1. Production integration remains
OFF in this phase. A later opt-in bridge must map the eight points to the 33-point
layout, carry source/derived masks, and version or supplement angle provenance
before schema validation. Original raw cache and v1 raw-mode outputs must remain
unchanged; refiner failure must not silently fabricate observations or Valid reps.
