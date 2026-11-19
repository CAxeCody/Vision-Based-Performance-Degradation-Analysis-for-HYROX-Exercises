# Residual-on-Linear TCN iteration

The original Direct TCN, its checkpoints and its evaluations are preserved.
This iteration first diagnoses that frozen model, then trains a separate model
whose output is a correction to the existing Linear Interpolation baseline.
Nothing is imported into the production Wall Ball pipeline.

## Run and reproduce

```powershell
$env:PYTHONPATH='src'
.\.venv-phase1\Scripts\python.exe -B -m hyrox.refinement.direct_diagnostics
.\.venv-phase1\Scripts\python.exe -B src/train_residual_tcn.py --diagnosis outputs/direct_diagnostics/<diagnostic_run>/diagnosis.json
```

Dependencies are the existing `requirements.txt` plus optional
`requirements-refinement.txt`. Both commands create new versioned directories;
no old result is overwritten. The training CLI defaults to the original Direct
run `outputs/tcn/20261029T044254Z-c4573092/`. All source, split, normalization,
mask and checkpoint references are saved in the new configuration.

## Direct model diagnosis

`direct_diagnostics.py` inspects a fixed Direct checkpoint (seed 5810), 62
eligible training clips with a fixed hip gap, all 390 validation cases, and
the three previously reported failure cases. These training/validation cohorts
have different masking distributions and are not a matched generalization test.

It checks training-only normalization, normalization round trips, every frozen
physical test mask after bilateral permutation, window endpoints, raw model
error on visible versus hidden points, and oracle spatial/temporal fits.
Oracle translation, scale or lag uses reference labels **only for diagnosis**;
none is applied as an inference correction or enters model inputs. Lag comparison
uses the same valid cohort at every lag. Window/padding and gradient behavior
also have automated tests. A negative bug search is evidence within these checks,
not proof that all implementation/annotation errors are impossible.

## Residual architecture and input contract

`residual_tcn.py` introduces `ResidualTCN` and a source-only `pack_input`:

```text
corrupted observed pose -> shared recover(..., "linear") -> baseline
corrupted pose + baseline + masks -> TCN -> normalized delta xy
refined missing pose = baseline + alpha * delta_xy_in_pixels
```

The network has five symmetric kernel-3 temporal convolutions with dilations
1/2/4/8/16, 64 hidden channels, ReLU/dropout 0.1 and a 1x1 output head.
The receptive field remains 63 source frames. **64,336 parameters**; the extra
parameters versus Direct are due to the richer input, not deeper/wider layers.

Input is `[B,63,8,9]` with these channels:

1. Observable normalized x/y (two channels).
2. Linear baseline normalized x/y (two channels).
3. Source visibility, observed mask, missing mask, linear-available mask and
   visibility-known mask (five channels).

Output is `[B,63,8,2]`, the coordinate **residual**, not the final pose. The last
layer's weights and biases initialize to zero. Both initial inference and an
alpha=0 policy are exactly Linear in pixel space, without normalization round-trip
drift. Residuals are converted by the saved training scale and image size, then
added directly to baseline pixels.

Input construction has no target-label argument. A separate `loss_target`
function computes supervised residuals only where the point is artificially
hidden, its reference label is valid, and the baseline is available. Missing
input coordinates are masked placeholders; hidden truth never constructs the
baseline, normalization features or input channels. Source visibility is kept
separately; unavailable-input visibility is masked in the tensor.

All originally usable observed points are copied bit-for-bit. Corrections are
applied only to missing points with a finite internal linear estimate. Edge gaps
or joints lacking two valid endpoints remain unavailable/NaN, even if the TCN
outputs a finite residual. No extrapolation or hidden-truth fallback is used.
Padding has zero masks and no loss. Natural missingness is distinct from the
artificial supervised mask.

## Training and validation-only selection

The frozen 84/21/117 clip split, side mapping and original 2,234 test masks are
unchanged. Training uses the same 620 stride-4 windows and scale/translation/
bilateral-mirror augmentation family as Direct. Training masks use gaps of
5/10/20 frames and knee/hip/ankle/leg, either side. Mask proposals with no valid,
interpolatable hidden target are retried; partial label masks are supported.
No train example, augmentation or adjacent window crosses the saved split.
Original-source and athlete identities remain unavailable, so residual same-person
or source overlap cannot be excluded by the existing clip/group checks.

Normalization is exactly the saved train-only Direct normalization, recomputed
and checked before training. Loss is MSE on eligible artificial missing points
only. Observed predictions do not need a learned identity loss because output
assembly enforces identity. AdamW: lr 0.0003, weight decay 0.0001, batch size 32,
gradient norm cap 1, maximum 60 epochs, patience 10, improvement 1e-7. Three seeds
5810/5811/5812 use deterministic CPU execution with four threads.

Smoke training uses a fixed 16-window training batch for 50 steps; it verifies
zero initial residual, finite gradients and decreasing loss. Formal models start
fresh. Checkpoint selection uses fixed validation hidden MSE, **including the
untrained zero-residual epoch 0 as a candidate**. After checkpoint selection,
choose alpha from `[0,0.1,0.25,0.5,0.75,1]` using validation hidden MSE; ties favor
the smaller alpha. The complete grid and selected value are saved per seed.

All three models and their alpha values are frozen before one formal test pass.
The report includes both alpha=1 and the validation-selected conservative result.
If validation selects zero, report equivalence to Linear rather than a learned
improvement. No test result controls alpha, epoch or architecture.

## Fair evaluation and overcorrection

Linear and Residual see exactly the same bounded 63-frame context as the original
Direct experiment. Check case identities and numerical Linear equality against
the historical benchmark. Import the three original Direct results unchanged;
do not retrain or select a Direct seed using this test. The benchmark has already
been inspected in earlier iterations, so this is a controlled iteration on an
existing benchmark, not a new untouched external test set.

Use shared JPE, Knee/Hip MAE, recovery coverage and valid-count metrics. Report
by gap length, missing-joint pattern and the original reference-derived bottom
proxy (minimum valid knee angle +/-5 frames, excluding endpoint minima). It is
not a manually annotated event, and no downstream repetition benefit is inferred.

`case_deltas.csv` records model-minus-Linear errors for every eligible case and
seed, including the unscaled model. Improvement counts use a predeclared 1e-6
tolerance for each metric; missing angle metrics remain N/A. The three-seed
mean case statistic is the mean of case errors, **not** an ensemble pose.
Easy and hard buckets use the median and 90th percentile of validation Linear
case JPE, frozen before testing; test data does not choose their thresholds.
Case-level majority wins, mean error, mean/median deltas and tail failures are
reported separately. A lower aggregate error does not prove most cases improved.

## Provenance and outputs

`test_predictions.npz` stores the original corrupted context coordinates,
original visibility, observed/artificial-hidden/frame-valid masks, linear
coordinates, unsupported masks, normalized model residuals and final predictions.
Per-point provenance codes: 0 unavailable; 1 unchanged observation; 2 Linear only;
3 Linear plus nonzero model residual. Alpha=0 never claims model correction.
Prediction confidence is unknown/NaN, not MediaPipe visibility. Original unmasked
annotations are referenced through the frozen dataset manifest; raw MediaPipe
caches are never opened for writing.

Other outputs include diagnostics, configuration/hashes, fixed split and mask
records, per-seed checkpoints/loss curves/alpha grids, full test/phase metrics,
condition summaries, comparison tables, per-case differences and selected
post-test diagnostic cases. Everything stays in ignored `outputs/`.

No Skeletal Constraints, Validity Detection or AQA are implemented here.
The results report determines whether further learning work is justified;
training completion alone does not authorize production integration.
