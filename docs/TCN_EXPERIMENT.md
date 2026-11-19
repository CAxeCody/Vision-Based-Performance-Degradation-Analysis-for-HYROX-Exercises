# Phase 3B-2: independent temporal pose recovery experiment

This experiment trains an optional TCN on human-annotated Penn Action squat
coordinates. It does not run or replace the production Wall Ball pose pipeline.

## Reproduction

```powershell
.\.venv-phase1\Scripts\python.exe -m pip install -r requirements-refinement.txt
.\.venv-phase1\Scripts\python.exe -B -m pytest
.\.venv-phase1\Scripts\python.exe -B src/train_pose_tcn.py --mapping-audit outputs/phase3b2_mapping_audit/decision.json
```

The current input is the frozen Phase 3B-1 run
`outputs/penn_action/20261029T042338Z-ac17b0d2/`. Each experiment exclusively
creates a new `outputs/tcn/<run>/` folder. Raw data, the original baseline run,
and all production modules/caches remain intact. The mapping decision and
preparation artifacts are local; on another machine reproduce the mapping audit
against its authorized dataset and retain evidence before marking it reviewed.

## Empirical mapping correction

Official Penn documentation names columns 2/8/10/12 (MATLAB one-based) as left
shoulder/hip/knee/ankle. The real release inspected here conflicts with those
anatomical names. All 13 front-facing and five back-facing **train/validation**
clips inspected in `outputs/phase3b2_mapping_audit/native_front_back.png` consistently
place those chains on the opposite anatomical side. This is visual evidence,
not a label correction inferred from a pose model's predictions or test error.

The standalone model therefore uses `penn_anatomical_swap_v1`:

| Model anatomical joint | Native zero-based column | MediaPipe index |
|---|---:|---:|
| left shoulder | 2 | 11 |
| left hip | 8 | 23 |
| left knee | 10 | 25 |
| left ankle | 12 | 27 |
| right shoulder | 1 | 12 |
| right hip | 7 | 24 |
| right knee | 9 | 26 |
| right ankle | 11 | 28 |

References: [Penn official labels](https://dreamdragon.github.io/PennAction/) and
[MediaPipe official landmark list](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
The empirical correction explicitly differs from Penn's published label names;
it is release-specific, based on the audit sample, and not a guarantee that every
frame has correct anatomy. Original files and the Phase 3A Penn adapter are not
rewritten. A test verifies that reordering coordinates **and swapping mask sides**
preserves exactly the original hidden physical joints and frames. Side-specific
results in this experiment use the corrected convention. Joint-center definitions
can still differ between Penn and MediaPipe.

## Data and augmentation

The original split remains 84 train / 21 validation / 117 test clips. No split is
changed to obtain better scores. Known clip and exact-duplicate groups stay
disjoint. Original source recordings and athletes are not reliably identified;
the existing residual risk of same-person/source overlap remains, and this is
not a cross-subject or guaranteed original-recording-disjoint experiment.

The original 520 full windows included only 162 training windows: stride 16 was
already overlapping, short clips were omitted and trailing frames discarded.
Training now uses stride 4, includes a final window covering each clip's tail,
and pads short clips to 63 frames with **zero observation/label-valid masks**.
This produces 620 training windows from the same 7,207 training frames. It does
not create new independent recordings or people. Validation/test never use these
augmented training windows. The smaller original masked-window count also
reflected rejection of a preset masking condition when its labels were missing.

Training chooses 5/10/20-frame gaps, knee/hip/ankle/leg patterns and either side
with reproducible epoch-varying random sampling. It permits partial reference
visibility; loss uses only valid hidden labels. It rejects masks with no hidden
supervision. Window augmentation is scale 0.9–1.1, translation +/-0.04 in
aspect-normalized coordinates and a 50% horizontal mirror with bilateral joint
permutation. The same augmentation is applied to coordinates, visibility and
validity masks. No smoothing or target-derived root centering precedes masking.

Input coordinates are centered on the image and divided by max(width,height),
then standardized using a mean and one isotropic standard deviation computed
from **training-only** visible valid points. Missing input coordinates are zero
tensor placeholders with masks. Hidden coordinates never enter model inputs.
Unknown FPS remains a source-frame timebase; there are no invented durations.

## Model and optimization

- Input `[B,63,8,5]`, output `[B,63,8,2]`.
- Flattened input channels: 8 joints x (x, y, visibility, observed, visibility-known).
- Five bidirectional Conv1d layers, kernel 3, dilations 1/2/4/8/16, hidden size 64.
- ReLU and dropout 0.1; final 1x1 output convolution. Receptive field 63 frames.
- **58,192 parameters**. Joint-channel mixing learns implicit spatial relations;
  there is no explicit skeletal-constraint loss in this baseline TCN.
- Direct coordinate prediction, not a residual added to Linear Interpolation.
- AdamW, learning rate 0.001, weight decay 0.0001, batch 32, gradient norm cap 1.
- Loss: hidden valid coordinate MSE + 0.05 x observed valid coordinate MSE.
- 60-epoch maximum, validation early stopping patience 10, improvement 1e-6.
- CPU PyTorch 2.5.1, four CPU threads, deterministic algorithms enabled.
- Seeds 5810, 5811, 5812; each independently retains its best validation weights.

Smoke training uses a fixed 16-window training batch for 40 steps and checks
finite gradients, output shape and decreasing loss. Formal training starts from
fresh seeds, not smoke weights. Validation uses 390 fixed eligible corruption
cases; early stopping uses hidden normalized coordinate MSE only. Train and
validation curves have different loss definitions and are labeled accordingly.

## Frozen evaluation protocol

All three best-validation checkpoints are saved and hashed before the first
test evaluation. The original 2,234 test masks are preserved, with side names
permuted consistently with the mapping correction. Hyperparameters are not
retuned after observing test performance.

For each mask, choose a 63-frame window centered on the missing interval,
clamped to clip boundaries. Short clips are mask-padded. Both Linear and TCN
receive **only the same available coordinates in that window**; neither can
read labels inside the gap. Linear uses valid endpoints inside the same window.
Observed points are copied unchanged when assembling the TCN refined pose.
Prediction confidence remains unknown and never overwrites source visibility.

Metrics use the existing shared evaluation code and valid independent Penn
labels: JPE in pixels, per-side knee/hip MAE, coverage and denominators. Summaries
are produced by gap length, joint pattern and motion-phase region, with all seed
results retained. Mean +/- standard deviation across three seeds is training
variation, not a confidence interval over unseen people.

Bottom-region evaluation uses the minimum valid reference knee angle for the
masked side, excludes endpoint minima, and marks +/-5 frames. This is an
**annotation-derived phase proxy**, not manually annotated squat-bottom/event
truth. It is used only to stratify the fixed test masks after predictions, never
to construct model inputs. Error is scored only on hidden points in the region.
No rep-event detection accuracy or downstream Wall Ball improvement is invented.

## Outputs

`config.json`, frozen splits and window indices, validation masks, smoke results,
per-seed `history.json` and `best.pt`, checkpoint hashes, full test/phase CSVs,
length/pattern/phase summaries, `loss_curves.png` and `test_comparison.png`.
The final validation report discusses the measured results and failure cases.
No model is installed into the production pipeline by this experiment.
