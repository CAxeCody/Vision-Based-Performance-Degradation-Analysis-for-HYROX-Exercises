# Penn Action real-data validation — 2026-10-29

All numbers below come from local real Penn Action annotations. No synthetic
experiment results are used in these tables. No model was trained.

Selected run: `outputs/penn_action/20261029T042338Z-ac17b0d2/`.
The earlier `20261029T042011Z-5be48306` attempt stopped on a dimension mismatch
before any baseline metrics; its inventory is preserved as an incomplete run.

## Inventory and quality

Read 2,326 MAT files, 15 action classes and 163,841 expected JPEG frame names.
All corresponding frame folders, filenames, annotation shapes and split labels
were present. This is a complete filename/label audit, not full image decoding
of all actions. Every accepted squat image was decoded and dimension-checked.

| Actual action label | Clips |
|---|---:|
| squat | 231 |
| bowl | 220 |
| pushup | 211 |
| pullup | 199 |
| tennis_serve | 186 |
| baseball_swing | 173 |
| baseball_pitch | 167 |
| golf_swing | 166 |
| tennis_forehand | 157 |
| bench_press | 140 |
| jumping_jacks | 112 |
| situp | 100 |
| strum_guitar | 94 |
| clean_and_jerk | 88 |
| jump_rope | 82 |

The initial squat subset contains 21,351 frames, 114 official training clips and
117 official test clips. Nine training clips were excluded: 1750–1753 and
1801–1805. Their annotation dimensions say 271 x 481 while JPEGs are 271 x 480.
No guessed scaling or coordinate rewriting was used; raw data was preserved.

Final subset: **222 clips, 20,496 decoded frames**. All eight coordinate pairs
are finite, but only **71.93%** are visible and usable; finite coordinates alone
are not valid supervision. Original visibility and unavailable-label masks are
retained. No raw coordinate is replaced with a fabricated zero observation.

| Dataset label | Usable annotation fraction |
|---|---:|
| left shoulder | 50.35% |
| left hip | 68.43% |
| left knee | 77.78% |
| left ankle | 83.51% |
| right shoulder | 52.70% |
| right hip | 75.44% |
| right knee | 82.39% |
| right ankle | 84.79% |

13-to-8 column mapping agrees with the official joint list. A seeded sample of
eight clips, three frames each (24 overlays), was inspected in `overlays/`.
Joint locations broadly align with shoulders/hips/knees/ankles and the displayed
frame; no systematic row shift was observed in the sample. This does not certify
all 20,496 frames. Clip 1739 highlights apparent anatomical-side ambiguity:
the dataset's left chain lies on image-left in a front-facing view. Official
column names are preserved; MediaPipe anatomical side equivalence remains
unverified. Visible labels may also be imperfect under clothing, load and
occlusion. Label-generation density/temporal interpolation was not audited.

## Split and leakage controls

| Split | Clips | Frames | 63-frame windows | Eligible masked tensor windows |
|---|---:|---:|---:|---:|
| Train | 84 | 7,207 | 162 | 125 |
| Validation | 21 | 1,976 | 52 | 38 |
| Test | 117 | 11,313 | 306 | 238 |

Official test membership was retained. Validation uses 20% (rounded up) of the
remaining official training duplicate groups, with fixed seed 5810. Decoded
nonblank-image hashing found shared frames connecting clips 1724 and 1861;
they are kept in the same split. No train clip needed exclusion for an exact
duplicate-group collision with official test. Clip/group disjointness checks
passed before window construction. 27 accepted clips are shorter than 63 frames
and produce no full windows (15 train, one val, 11 test).

**This is a clip/group split, not Cross-Subject Split.** Athlete and original
source identities are unavailable. Same-person/source overlap, recompressed
duplicates and cropped derivatives remain possible. The experiment is therefore
a controlled clip-level benchmark with a documented residual leakage risk,
not proof of subject-independent generalization. Strengthen source grouping
before interpreting a future TCN's generalization.

## Real held-out baseline

2,234 eligible masks, 6,702 metric rows across the three methods. Of 2,808
requested clip/length/pattern/side combinations, 574 lack a fully usable gap
and valid endpoints and are explicitly logged. Cases span 5/10/20 frames,
knee/hip/ankle/full ipsilateral leg, both sides. No FPS was supplied by the
release, so durations in seconds are unavailable.

| Method | Gap (frames) | Joint coverage | JPE (px) | Knee MAE (deg) | Hip MAE (deg) |
|---|---:|---:|---:|---:|---:|
| Raw | 5 / 10 / 20 | 0% | N/A | N/A | N/A |
| Linear | 5 | 100% | 0.9795 | 1.2674 | 1.6018 |
| Linear | 10 | 100% | 1.5048 | 1.9736 | 2.2785 |
| Linear | 20 | 100% | 2.7015 | 3.7502 | 3.9420 |
| Bounded (4-frame maximum) | 5 / 10 / 20 | 0% | N/A | N/A | N/A |

JPE is aggregated over recovered hidden reference joints. Knee/Hip MAEs pool
the two dataset sides by recovered angle count, and only score triplets with
valid reference joints. Per-side counts/coverage and image-diagonal JPE are
available in `baselines/metrics.csv`; length/pattern summaries are exported too.
Methods use identical masks within each length. Eligibility differs by length,
so these are not strictly paired cohorts across the three lengths.

Bounded interpolation uses the shared interpolation kernel with an explicit
four-frame cap because physical FPS is unknown; it is expected to recover none
of these longer gaps. This does not mean its error is zero. Full linear's 100%
coverage follows from selecting internal gaps with valid endpoints; it is not
100% recovery of natural occlusions. These results measure completion of clean
human-labeled trajectories, not correction of MediaPipe predictions or actual
anatomical accuracy. There is no independent repetition-event truth here, so
no downstream repetition improvement is claimed.

Visual artifacts, kept local:

- `overlays/contact_sheet.png` and 24 individual annotated original frames.
- `baselines/baseline_comparison.png`: JPE, Knee/Hip MAE and coverage curves.
- `baselines/mask_plans.json`, `predictions.npz`, `masked_inputs.npz`: replayable evidence.

## TCN preparation and regression

520 full windows of 63 source frames, stride 16. The cyclic masked-window
interface yields 125/38/238 eligible train/val/test examples and separately logs
37/14/68 ineligible window conditions. These overlapping windows are not
independent new recordings. The current training subset is small: sufficient
to test a small TCN implementation, not to promise useful accuracy gains.

Actual CPU PyTorch 2.5.1 batches were generated for each split and saved as `.pt`:
input `[32,63,8,5]`, target `[32,63,8,2]`, float32, with independent boolean
observation, label-valid, artificial-hidden and loss masks. Image-center / max
dimension normalization preserves aspect ratio and does not use hidden targets.
No model/optimizer/training loop was constructed. Optional dependency installation
is separate from production requirements. Follow the integration guide to use
the Dataset/DataLoader. Final TCN testing must replay full-clip baseline masks
and reconcile overlapping outputs before scoring.

**127 tests passed** (115 existing plus 12 Penn/tensor tests). Production Wall
Ball regression reused its existing cache: 213 frames and three candidate reps.
New production output:
`outputs/penn_production_check/2746e9f7bedd37f9/20261029T042800Z-04465e69/`.
No production segmentation/features/schema files were changed, no raw data or
previous experiments were overwritten, and no Git commit or push was performed.
