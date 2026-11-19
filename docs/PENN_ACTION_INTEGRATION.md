# Phase 3B-1: real Penn Action integration

Penn Action is now the primary available refinement dataset. Fit3D remains an
optional adapter; no Fit3D download or account is needed for this workflow.

## Run locally

```powershell
# Optional tensor/plot dependencies, separate from the shared production environment.
.\.venv-phase1\Scripts\python.exe -m pip install -r requirements-refinement.txt
.\.venv-phase1\Scripts\python.exe -B src/prepare_penn_action.py --root data/Penn_Action
```

The default action is the actual MATLAB label **squat**, not the README plural
`squats`. `--actions` accepts exact action labels. Each run gets a new directory
under `outputs/penn_action/`; images, coordinates, masks, tensor examples and
metrics stay local in this ignored directory. Raw data stays in ignored `data/`.
Do not commit or upload either directory. This command does not train a model.

## Annotation contract

The native release contains `frames/<clip>/<1-based frame>.jpg`,
`labels/<clip>.mat`, README and MATLAB visualization tools. The official split
is embedded in each MAT file (`train=1` training, `train=-1` testing); there is
no separate split file in this release. No frame rate, reliable athlete identity
or original source-video identity is included in these MAT files.

The [official joint list](https://dreamdragon.github.io/PennAction/) matches the
existing Phase 3A adapter. In canonical pose8 order:

| Common joint | MATLAB column (1-based) | NumPy index |
|---|---:|---:|
| left_shoulder | 2 | 1 |
| left_hip | 8 | 7 |
| left_knee | 10 | 9 |
| left_ankle | 12 | 11 |
| right_shoulder | 3 | 2 |
| right_hip | 9 | 8 |
| right_knee | 11 | 10 |
| right_ankle | 13 | 12 |

`sequence_from_labels` calls the existing `from_penn_action_labels` adapter.
Official `tools/CreatePointLightDisplay.m` indexes pixels via MATLAB `sub2ind`;
the importer subtracts one from x/y before drawing on zero-based images. Label
row zero maps to `000001.jpg`. The constant translation leaves joint angles
and position differences unchanged. Left/right retain the official dataset label
names. Anatomical side equivalence to MediaPipe is **not verified**: for example,
the front-facing overlay of clip 1739 places the dataset's left chain on the
image's left side. Mirroring/label-side conventions require a separate audit
before cross-dataset refinement. No inferred side swapping is performed. The
within-Penn baseline compares prediction and reference in the same column order;
bilateral aggregate errors remain meaningful for that task.

Original coordinates and binary annotation visibility are retained. Only finite,
visible, in-image labels are usable supervision. Invisible finite coordinates are
not silently treated as ground truth. Metadata says `source_type=ground_truth`,
`is_synthetic=false`; no MediaPipe prediction serves as a reference.

All label shapes, frame names/counts and directory identities are checked.
Every selected frame is decoded and its dimensions verified. First-frame
dimension mismatches are explicitly excluded without guessed coordinate scaling;
an unexpected decode/size failure within an accepted clip stops the run.

## Time and identity limitations

No FPS is fabricated. Pose8 metadata explicitly uses `timebase=frame_index`,
`fps_known=false`, `timestamp_units=source_frame_index_not_seconds`. The numeric
rate of 1 is an indexing convention for existing array interfaces, not a claim
that the video runs at 1 FPS. Baseline `gap_seconds` is empty. Do not feed this
timebase to the production video pipeline as physical seconds.

The small optional extension to refinement `PoseSequence` allows `athlete_id=null`
only with `subject_identity_available=false` and `split_unit=clip_group`. Existing
known-subject validations remain intact. Clip IDs are never presented as athlete
IDs. `recording_id` denotes only the released clip; original recording and camera
IDs remain unavailable. The supplied coarse viewpoint is retained separately.

Official test clips stay in test. Images are hashed after decoding; nonblank
exact shared frames connect clips into a duplicate group. Training clips whose
group overlaps official test are excluded. The remaining training groups are
split deterministically: approximately 80% training / 20% validation, seed 5810.
Split assignment precedes windows and masks. No clip or detected duplicate group
may cross splits. This is **not a cross-subject or guaranteed original-source
split**: different clips may contain the same person/source without exact shared
frames, and recompression/cropping can hide duplicates. That residual risk must
be reported in any model comparison. Later manual source grouping can strengthen
the protocol before strong generalization claims.

## Real baseline experiment

The experiment is clean human-annotated trajectory gap completion, not correction
of natural MediaPipe errors. It reuses Phase 3A `make_plan`, `apply_mask`,
`recover`, `evaluate`, `aggregate`, and `run_experiment`.

- Official held-out test clips only; 5, 10, 20 missing frames.
- Both sides; knee, hip, ankle, or hip/knee/ankle together.
- One deterministic random eligible interval per clip/length/pattern/side.
- Eligibility requires visible usable labels throughout the gap plus both endpoints.
  Cases without such a gap are logged, not replaced with synthetic points.
- Raw, full linear and bounded interpolation receive exactly the same masks.
  The bounded kernel is reused with an explicit **four-frame** limit. This is a
  frame-domain reference setting, not a claimed equivalent physical duration to
  Wall Ball's 0.15-second setting. It cannot recover the requested 5/10/20 gaps.
- No temporal smoothing before masking. Ground truth is passed to evaluation only.
- Errors are conditional on recovered points. Zero recovery means N/A error;
  always report coverage and eligible/recovered counts alongside errors.

`metrics.csv` includes per-side Knee/Hip MAE, pixel and image-diagonal JPE,
coverage and counts. `summary_by_length.csv`, `summary_by_pattern.csv`, and
`summary.json` summarize the same cases. `baseline_comparison.png` compares
conditional errors and recovery coverage. The JSON mask plans are fixed and
replayable; skipped cases are recorded in `mask_eligibility.json`.

Penn Action has no independently marked squat-bottom or rep-boundary events in
this release. No event-detection benefit is claimed and no event errors are
invented. Natural occlusion recovery accuracy and Wall Ball transfer require
additional independent supervision/evaluation.

## Temporal windows and optional PyTorch

`temporal_windows.json` stores `[start_frame,end_frame)` windows of length 63,
stride 16, within one clip and one split. Short clips/tails are not padded with
invented observations. `torch_data.MaskedWindowDataset` loads the existing pose8
manifest, applies masks before constructing inputs, and returns:

| Field | Shape / meaning |
|---|---|
| x | float32 `[T,8,5]`: normalized x/y, visibility, observed, visibility-known |
| y | float32 `[T,8,2]`, independent target coordinates |
| label_valid | bool `[T,8]`, valid visible reference labels |
| hidden | bool `[T,8]`, artificial missingness |
| observed | bool `[T,8]`, input availability after masking |
| loss_mask | hidden AND label_valid |
| clip, start_frame, end_frame | provenance within the frozen split |

Normalization subtracts image center and divides both axes by max(width,height).
It uses no hidden GT root position or fitted test statistics. Tensor zeros are
masked placeholders; raw coordinate NaNs/provenance remain in pose8 data.

```python
from torch.utils.data import DataLoader
from hyrox.refinement.torch_data import MaskedWindowDataset

dataset = MaskedWindowDataset(
    "outputs/penn_action/<run>/dataset_manifest.json",
    "outputs/penn_action/<run>/temporal_windows.json", "train")
batch = next(iter(DataLoader(dataset, batch_size=32, shuffle=False)))
x_tcn = batch["x"].flatten(2).transpose(1, 2)  # [B,40,63]
# Target [B,63,8,2]; no model or optimizer is constructed here.
```

`tensor_example_{train,val,test}.pt` are real-data batches, not model weights.
`tensor_window_masks.json` records their deterministic masking plan. These window
examples validate the training interface and use cyclic gap/pattern/side strata;
ineligible strata are skipped and counted. They are **not the final benchmark**:
future full-clip test inference must reuse `baselines/mask_plans.json`, merge
overlapping predictions and evaluate each concealed point once with the same
eligibility and denominators as the non-learning baselines.

Production Wall Ball modules, shared output schemas and raw pose caches are
unchanged. PyTorch imports occur only in the optional refinement tensor module.
No TCN, learning-based refinement or AQA is implemented by this integration.
