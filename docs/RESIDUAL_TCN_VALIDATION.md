# Residual TCN iteration: frozen evaluation

Residual prediction largely removes Direct TCN's error, but is not a general
replacement for Linear Interpolation. Long gaps near the reference squat bottom
improve; short gaps and most individual cases worsen. Production remains unchanged.

## Artifacts and reproducibility

- New experiment: `outputs/residual_tcn/20261029T050546Z-2619d376/`.
- Direct diagnosis: `outputs/direct_diagnostics/20261029T045650Z-3b26d195/`.
- Historical Direct: `outputs/tcn/20261029T044254Z-c4573092/`, preserved.
- Data: `outputs/penn_action/20261029T042338Z-ac17b0d2/`, preserved.
- Implementation and command: [experiment guide](RESIDUAL_TCN_EXPERIMENT.md).

The new experiment contains configuration/source hashes, original split and mask
identifiers, training-window indices, validation masks, three best checkpoints,
epoch histories, frozen scaling decisions, predictions with provenance,
`comparison.csv`, `COMPARISON.md`, `case_deltas.csv`, and
`case_improvement_counts.csv`. The full comparison includes each gap, masking
pattern, and phase. These local artifacts are ignored by Git.

## Direct TCN diagnosis before training

No normalization, mask alignment, or indexing bug was found in the inspected
paths. This is an audit result, not proof that all possible bugs are absent.

- Recomputed training-only normalization matches the historical checkpoint.
  Maximum normalization round-trip error is 0.0000164 px.
- All 2,234 frozen masks retain identical physical joints after the existing
  anatomical-side permutation. All contexts contain both interpolation endpoints.
- The existing side-mapping decision and 18-clip front/back visual audit were
  retained. No second swap was introduced. Mapping evidence remains empirical,
  not a guarantee that every dataset annotation is anatomically correct.
- Raw model predictions on observed joints have mean JPE 12.10 px on validation;
  artificial missing joints have 12.27 px. The final Direct output copies observed
  joints, so its composed observed error is zero; this must not be confused with
  the raw network's error.
- On 62 training clips with fixed right-hip masks, raw observed/hidden errors are
  11.86/13.70 px. The model has substantial error even on training trajectories.
  Those masks differ from validation, so these numbers do not estimate an
  overfitting gap directly.
- Diagnostic oracle translation reduces validation hidden JPE to 11.19 px;
  scale plus translation reduces it to 10.86 px. Three historical failures go
  from 75.07 to 43.63 px after scale/translation. Global spatial bias explains
  some error, but not all. Oracle fitting uses labels only for diagnosis, never
  model inputs or the fair test comparison.
- Lag searches over +/-5 frames do not show one shared temporal offset. Many
  minima occur at search boundaries; this does not justify applying a fixed shift.

The evidence supports an inaccurate absolute-coordinate predictor, with spatial
bias and limited motion coverage, rather than a simple reversible coordinate bug.
Only 84 training clips are available. Direct prediction must relearn positions
that interpolation already estimates well. Training-data size and domain
generalization are plausible limitations, not experimentally isolated causes.

## Data, model and training

222 squat clips: train 84 (7,207 frames), validation 21 (1,976), test 117 (11,313).
The 620 overlapping training windows are correlated samples, not 620 independent
recordings. The original complete-window requirement yielded 520 across all
splits, including 162 training windows. Partial masks, short-sequence padding,
tail windows and stride 4 increase usable training contexts without crossing
clip boundaries. Existing clip/known-duplicate grouping is retained. Subject IDs
are unavailable: this is not a cross-subject evaluation, and unknown source-video
duplicates cannot be ruled out. The same test set informed the decision to try
this iteration; it is not a fresh external benchmark.

Residual TCN has **64,336 parameters**, five 64-channel temporal convolutions,
kernel 3, dilations 1/2/4/8/16, 63-frame bidirectional receptive field and dropout
0.1. Input `[B,63,8,9]` contains observed xy, Linear xy, visibility, observation
mask, missing mask, Linear availability and visibility-known mask. Output
`[B,63,8,2]` is a residual. The final layer starts at zero. Loss uses only
artificially hidden, reliable labels with an available Linear estimate.

Linear is computed from corrupted observations inside the same context as the
network. Hidden truth is never used for input features. Observed xy is copied
exactly. Unsupported edge gaps remain NaN and are excluded from the residual
loss. Raw visibility is preserved and model confidence remains unknown; saved
provenance distinguishes observed, Linear, model-corrected and unavailable values.

AdamW, learning rate 0.0003, weight decay 0.0001, batch 32, gradient clipping 1,
60 epochs maximum, patience 10. Normalization uses only training observations.
Smoke loss decreased from 0.007266 to 0.003129 (last-five-step mean), with finite
gradients. Epoch zero is an eligible exact-Linear checkpoint. After validation
early stopping, alpha is selected from 0/0.1/0.25/0.5/0.75/1, using validation
hidden-coordinate MSE only. All three selected alpha=1; scaling therefore did
not suppress overcorrection in this experiment.

| Seed | Best epoch | Epochs run | Best validation MSE | Linear validation MSE |
|---|---:|---:|---:|---:|
| 5810 | 56 | 60 | 0.00231166 | 0.00282888 |
| 5811 | 58 | 60 | 0.00224899 | 0.00282888 |
| 5812 | 39 | 49 | 0.00226854 | 0.00282888 |

See `loss_curves.png` for training and validation histories. Training masks and
augmentation change per epoch, so training loss is noisier and is not measured
on the fixed validation cohort. Checkpoints and alphas were frozen before the
single formal residual test evaluation; no test-driven retuning followed.

## Frozen test results

Same 2,234 cases, same 5/10/20-frame masks and same maximum 63-frame context.
Historical Direct scores are imported without retraining. Recomputed Linear
JPE matches history exactly (maximum case difference 0 px). All methods recover
100% of eligible artificial missing joints in this endpoint-supported protocol;
this does not establish recovery of arbitrary natural or edge occlusions.

Entries below are JPE px / knee MAE degrees / hip MAE degrees. TCN entries are
means across three seeds, not ensemble-pose evaluation. Aggregation weights
eligible joint/angle observations, not clips or cases equally.

| Gap | Linear | Direct TCN | Residual TCN |
|---|---|---|---|
| 5 | 0.980 / 1.267 / 1.602 | 15.002 / 16.464 / 16.572 | 1.169 / 1.551 / 1.930 |
| 10 | 1.505 / 1.974 / 2.279 | 14.963 / 16.309 / 16.642 | 1.634 / 2.198 / 2.542 |
| 20 | 2.701 / 3.750 / 3.942 | 15.917 / 16.733 / 16.655 | 2.591 / 3.463 / 3.586 |
| All | 2.086 / 2.857 / 3.100 | 15.496 / 16.568 / 16.639 | 2.092 / 2.806 / 3.030 |

Residual all-gap seed SD: JPE 0.014 px, knee 0.030 degrees, hip 0.065 degrees.
At 20 frames: 0.004 px, 0.015 degrees and 0.045 degrees. These are population
SDs of three seeds, not confidence intervals for generalization to new people.
The full CSV includes Direct SDs and all pattern/phase subdivisions.

### Squat-bottom proxy and masking patterns

The bottom region is reference knee-angle minimum +/-5 frames, not manually
annotated events. No repetition-boundary or event-detection improvement is claimed.

| Region | Linear JPE / knee / hip | Residual JPE / knee / hip |
|---|---|---|
| Bottom, all gaps | 2.851 / 4.704 / 5.374 | 2.400 / 3.810 / 4.556 |
| Bottom, 20 frames | 3.863 / 6.358 / 6.800 | 2.945 / 4.662 / 5.088 |
| Other frames, all gaps | 1.978 / 2.475 / 2.711 | 2.073 / 2.581 / 2.793 |

20-frame whole-leg masks improve knee MAE 6.635 -> 5.804 degrees and hip MAE
5.204 -> 4.660. Hip masks improve JPE 5.149 -> 4.666 px. However isolated knee
masks at 20 frames worsen knee MAE 3.633 -> 3.687 despite slightly improved JPE.
Ankle masks worsen at every gap length. Short bottom-region gaps also worsen.
These differences are consistent with temporal curvature helping some long
gaps, while unnecessary residuals disturb already accurate interpolation.

### Per-case changes and failures

Counts use each case's mean metric across three seeds, with a fixed 1e-6 tie
tolerance. A case can improve JPE while worsening angles.

| Metric | Eligible cases | Improved | Worsened |
|---|---:|---:|---:|
| JPE | 2,234 | 749 | 1,485 |
| Knee MAE | 1,885 | 668 | 1,217 |
| Hip MAE | 920 | 374 | 546 |

Only 209/1,196 easy cases improve JPE, versus 133/187 hard cases. Easy/hard
cutoffs (Linear JPE 1.176 / 4.313 px) were fixed from validation, not test.
Even for 20-frame gaps only 308/710 cases improve JPE. Larger improvements in
a minority of difficult cases reduce the aggregate while many small errors rise.
Equal-case mean knee change is +0.083 degrees (worse), despite the pooled
observation-weighted MAE decreasing. Both summaries matter.

Post-hoc diagnostic examples, not new selection criteria:

- Clip 1790, right hip, 20 frames: JPE 14.387 -> 5.029 px; knee improves
  7.889 -> 3.257 degrees, but hip worsens 1.884 -> 3.014. Position improvement
  alone does not guarantee angle improvement.
- Clip 1791, left hip, 5 frames: JPE 1.208 -> 12.257 px; knee 0.843 -> 9.948
  degrees. The learned correction can be much larger than the required change.
- Clip 1714, left hip, 5 frames: JPE 1.015 -> 4.846 px, another unnecessary
  correction of an already good interpolation.

See `case_differences.png`, `diagnostic_cases.json`, `all_models.png`,
`residual_detail.png` and `bottom_comparison.png`. These examples identify
overcorrection; they do not isolate a unique causal training mechanism.

## Validation and recommendation

147 automated tests passed, including zero initialization, hidden-truth input
isolation, visibility preservation, observed-coordinate identity, unsupported
edges, padding, masked gradients and augmentation consistency. A production
cache-based regression run returned 213 frames and three candidate repetitions
under `outputs/residual_production_check/2746e9f7bedd37f9/20261029T051244Z-015879de/`.
All four production CSVs match the retained reference exactly after removing
`run_id`. Hashes of Wall Ball, shared features, pipeline and pose source files
match the pre-iteration values; the audited historical Direct checkpoint hash
also remains unchanged.

Do not replace production coordinates with this model. The experiment uses
human-annotated squat trajectories with artificial missing blocks, not natural
MediaPipe errors, Wall Ball domain data or calibrated confidence. Penn FPS is
unknown (frame-index timebase). There is no downstream event ground truth.

For a course project, this is sufficient evidence to retain Linear as the
default and pause model-complexity expansion. Skeletal constraints are not the
next priority: fixed 2D bone lengths are viewpoint-dependent and would not
automatically solve unnecessary short-gap corrections. A further learning study
would need a separate holdout and validation-only abstention/angle-aware study,
plus Wall Ball annotation, rather than repeated tuning on this test set.
Prioritizing Wall Ball validity evidence is reasonable, while retaining this
mixed-result residual experiment as a documented research iteration. No
validity classifier, skeletal constraint or AQA implementation was added.

New code: `direct_diagnostics.py`, `residual_tcn.py`, `residual_experiment.py`,
`residual_report.py` under `src/hyrox/refinement/`, CLI
`src/train_residual_tcn.py`, and `tests/test_residual_tcn.py`. README and these
two residual documents describe the optional experiment. Production algorithms,
raw caches and previous experiment outputs are preserved; no commit or push.
