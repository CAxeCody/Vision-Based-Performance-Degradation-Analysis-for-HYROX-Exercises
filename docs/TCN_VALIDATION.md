# Phase 3B-2 results — 2026-10-29

**The current direct-coordinate TCN did not outperform Linear Interpolation.**
This conclusion holds for all three tested gap lengths, all missing-joint
patterns, and the annotation-derived bottom region. The trained model should
not replace Wall Ball coordinates in production.

Run: `outputs/tcn/20261029T044254Z-c4573092/`.
Protocol/code: [TCN experiment](TCN_EXPERIMENT.md).

## Mapping and data

Before training, native-column overlays were inspected for all 13 front and
five back train/validation clips. The native published "left" columns consistently
appeared on the opposite anatomical side. A separate versioned model-input
mapping swaps the two four-joint chains. Raw files, the earlier adapter and
Phase 3B-1 results remain unchanged. The decision, clip list and images are in
`outputs/phase3b2_mapping_audit/`. A supplementary front/back/left/right overlay
comparison is `corrected_viewpoints.png`; side views can be less decisive because
of occlusion. This is a documented empirical release correction, not a universal
assertion about other Penn releases or perfect joint-center correspondence to
MediaPipe. Remaining annotation errors are possible.

Tests verify the side permutation preserves the same physical hidden points.
As an end-to-end check, the recomputed same-context Linear JPE matches the
previous experiment **exactly for all 2,234 cases (maximum difference 0.0 px)**.

| Item | Actual amount |
|---|---:|
| Accepted real clips / frames | 222 / 20,496 |
| Train clips / frames | 84 / 7,207 |
| Validation clips / frames | 21 / 1,976 |
| Test clips / frames | 117 / 11,313 |
| Original full windows, all splits | 520 |
| Original full training windows (stride 16) | 162 |
| New training windows (stride 4, tail coverage, masked short-clip padding) | 620 |
| Fixed validation corruption cases | 390 |
| Frozen test corruption cases | 2,234 |
| Train-only valid points for normalization | 42,652 |

The original windows were already overlapping. More overlap, valid-label loss,
scale/translation/mirror augmentation and short-clip padding increase training
examples but not independent people or recordings. The split is frozen at clip
and detected duplicate-group level. Penn lacks reliable athlete/original-source
IDs, so source-recording independence cannot be fully verified; do not describe
this as Cross-Subject Split or as eliminating every possible leakage source.

## Training

TCN: five symmetric kernel-3 convolutions, dilation 1/2/4/8/16, 64 hidden
channels, 63-frame receptive field, ReLU/dropout 0.1 and 1x1 coordinate head.
Input `[B,63,8,5]`, output `[B,63,8,2]`; **58,192 parameters**.
This TCN mixes joint channels but has no explicit skeletal loss or linear skip
connection. AdamW, lr 0.001, weight decay 0.0001, batch 32, gradient clip 1.

Train-only aspect-preserving normalization: mean `[-0.00381689, 0.09720019]`,
isotropic scale `0.11172385` after image-center/max-dimension normalization.
No hidden-coordinate feature computation or test normalization fitting occurs.

Smoke training: 40 steps on 16 training windows, mean first-five loss **0.96731**,
mean last-five loss **0.08314**, finite gradients and correct output shape.
Formal runs initialize fresh models independently from seeds 5810/5811/5812.

| Seed | Initial train loss | Final train loss | Best validation hidden MSE | Best epoch |
|---|---:|---:|---:|---:|
| 5810 | 0.76206 | 0.05676 | 0.038551 | 60 |
| 5811 | 0.78736 | 0.06521 | 0.040955 | 53 |
| 5812 | 0.78368 | 0.05858 | 0.045690 | 57 |

All reached the preset 60-epoch cap before patience=10 stopping triggered.
This does not prove optimization was exhausted. Train loss includes 0.05 times
observed-point MSE and random augmentation; validation is fixed hidden-only MSE,
so their values should not be interpreted as identical distributions.

Each seed's best-validation checkpoint was saved and hashed before any test
evaluation. No parameter was changed after seeing test scores. There is one
formal three-seed run, not a test-selected best experiment.

## Complete held-out comparison

Both methods see the same observed 63-frame window around each original gap.
No hidden annotation enters either input. Errors refer to recovered hidden
valid reference points; Knee/Hip MAE pools both anatomical sides by angle count.
TCN values are mean +/- population SD over three seeds, not subject confidence
intervals. Full per-side results and denominators are in `test_metrics.csv`.

| Gap | Linear JPE px | TCN JPE px | Linear knee deg | TCN knee deg | Linear hip deg | TCN hip deg |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 0.9795 | 15.0021 +/- 0.6281 | 1.2674 | 16.4642 +/- 0.6669 | 1.6018 | 16.5720 +/- 1.2663 |
| 10 | 1.5048 | 14.9630 +/- 0.7638 | 1.9736 | 16.3095 +/- 0.7393 | 2.2785 | 16.6423 +/- 1.1688 |
| 20 | 2.7015 | 15.9168 +/- 0.9301 | 3.7502 | 16.7330 +/- 0.5210 | 3.9420 | 16.6546 +/- 1.2154 |
| All cases, count-weighted | 2.0864 | 15.4959 +/- 0.8255 | 2.8573 | 16.5683 +/- 0.5950 | 3.0997 | 16.6387 +/- 1.2064 |

Joint recovery coverage is **100% for both methods** on these eligible internal
gaps. Coverage measures availability, not correctness. Different gap lengths
have different eligible cohorts. The experiment does not establish natural
occlusion recovery, MediaPipe-error correction or repetition-segmentation gains.

At 20 frames, JPE by missing pattern:

| Pattern | Linear px | TCN px |
|---|---:|---:|
| Knee | 2.7773 | 15.1682 +/- 1.1549 |
| Hip | 5.1488 | 17.5319 +/- 0.7318 |
| Ankle | 0.5274 | 14.2856 +/- 0.2704 |
| Entire ipsilateral leg | 2.7419 | 16.3694 +/- 1.2160 |

All lengths, all patterns, Knee/Hip metrics and coverage are tabulated in the
run's `COMPARISON.md` and `comparison_mean_sd.csv`. Ankle-only masking does not
affect the hip-angle triplet; its hip error is correctly N/A.

## Squat-bottom region

There are no manual event labels. The region is a **reference-derived phase
proxy**: the masked side's minimum valid knee angle, +/-5 frames, excluding
minima at clip endpoints. It is determined only for evaluation, never used as
a model input. 1,958 test cases have a usable reference minimum; only hidden
points overlapping the region contribute to the table.

| Gap | Linear JPE px | TCN JPE px | Linear knee deg | TCN knee deg | Linear hip deg | TCN hip deg |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 1.0333 | 13.1668 +/- 1.2825 | 1.6503 | 16.6495 +/- 1.9413 | 1.9553 | 15.0810 +/- 2.4856 |
| 10 | 1.7386 | 15.1707 +/- 1.3241 | 2.7312 | 17.9189 +/- 1.3320 | 3.7982 | 18.5895 +/- 1.5123 |
| 20 | 3.8627 | 15.3829 +/- 1.7262 | 6.3575 | 19.5855 +/- 1.0614 | 6.8002 | 19.2310 +/- 1.3774 |

Thus there is no aggregate TCN advantage at long gaps or near the reference
bottom. These are phase-stratified pose errors, not squat-bottom detection or
rep-boundary errors. The phase proxy may be unreliable in partially labeled,
multi-cycle or mislabeled sequences.

## Failure cases and interpretation

For a fixed seed (5810), three distinct clips with the largest deterioration
were inspected after freezing evaluation; no retraining followed:

| Clip / case | Gap / pattern | Linear JPE px | TCN JPE px |
|---|---|---:|---:|
| 1714 / 542 | 5 / right hip | 0.9834 | 92.6793 |
| 1704 / 465 | 5 / right hip | 4.4540 | 72.0099 |
| 1725 / 636 | 5 / right hip | 0.5812 | 60.5303 |

`failure_trajectories.png` shows large horizontal offsets despite neighboring
observed points and a relatively smooth reference trajectory. Clip 1714 also
has a strongly off-center person/camera viewpoint and incomplete joint context.
These observations support a failure of accurate absolute-coordinate recovery;
they do not identify a single proven causal mechanism.

Plausible contributing factors: only 84 independent training clips; limited
viewpoint/body-position coverage; direct coordinate regression without explicit
endpoint anchoring; many unavailable labels; and a very strong interpolation
baseline on smooth, labeled motion. Loss decreases substantially, so this is
not simply a non-running optimizer. The cap may leave optimization incomplete,
but more epochs were not selected after test inspection.

## Next decision

Soft skeletal constraints are worth a **validation-only ablation**, especially
for implausible relative joint locations, but they are not the first solution
to large coordinate offsets. Bone-length constraints alone cannot determine
global translation, and fixed 2D bone lengths are inappropriate across viewpoints
and articulation. Prioritize an observation-anchored/residual-on-interpolation
design and better source/annotation audits before expanding model complexity.
Then compare the same model with/without soft relative-length or angle losses
using training/validation data and a predeclared test protocol. These are future
experiments, not implemented improvements or promised gains.

**Not ready to replace Wall Ball poses.** Beyond this negative benchmark, Penn
and MediaPipe have different joint definitions/visibility distributions; FPS is
unknown, natural occlusion supervision is incomplete, and downstream event truth
is absent. Keep raw poses and the current shared pipeline as the production path.

## Artifacts and tests

- Model/training: `seed_*/best.pt`, `history.json`, `config.json`, `smoke.json`,
  `frozen_checkpoints.json`, frozen splits/window indices/validation masks.
- Evaluation: complete test/phase CSVs, JSON summaries, `COMPARISON.md`,
  `comparison_mean_sd.csv`, `failure_cases.json`.
- Figures: `loss_curves.png`, `test_comparison.png`, `bottom_comparison.png`,
  `failure_trajectories.png`; separate mapping evidence as described above.
- **136 automated tests passed**, including side-mask invariance, train-only
  statistics, hidden-target input isolation, padding masks, context endpoints,
  model dimensions and finite gradients.

No production Wall Ball segmentation/features/schema or raw cache was modified.
No historical results were overwritten. No Validity Detection, AQA, Git commit
or push was performed.
