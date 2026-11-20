# Phase 4C: frozen ball detection audit (human labels pending)

The annotation/evaluation workflow and three non-learning methods have been
implemented and run. **Actual human-ground-truth Precision, Recall, center error
and tracking coverage are not available yet.** No existing predictions or Codex
visual estimates were promoted to human labels. The user must complete the blind
annotation session before the formal evaluation command will accept the data.

## Frozen experiment

`outputs/ball_evaluation/20261029T072959Z-e5999590/`

54 unique original-resolution frames cover six candidate strata (nine each):
held/bottom, rising/occlusion, fast flight, target proximity, descending, and
catch/occlusion. These phase descriptions select challenging examples, not true
visibility or contact labels. Source video is the same 213-frame Wall Ball clip.
Frames are after frame 55 so all methods have the same evaluation opportunity
after CSRT initialization. Development has 18 frames through frame 104; the
remaining 36 are `audit_test`. The opening shot is excluded.

This video has already been inspected and used to choose Phase 4B templates.
Neither split is a pristine independent benchmark; neighboring frames are highly
correlated. No cross-video/generalization conclusion is valid. All methods,
parameters, initialization and predictions are frozen before human labels. Do
not use audit-test labels to select thresholds, templates or a winning model.
Any future tuning needs development-only labels and a NEW unseen video for final
testing. Synthetic metric unit tests are not real-video performance results.

## Methods actually run

- **Template Matching**: import unchanged Phase 4B image boxes. No new thresholds.
- **CSRT**: installed OpenCV 4.11.0 tracker, initialized once at frame 55 with
  the previously visually annotated box. No ground-truth resets or test-label
  updates. Returned boxes are tracker estimates, not verified observations.
  Track update success is not a confidence probability. KCF is available but
  not separately run to avoid an unnecessary model-selection sweep.
- **Shape/motion**: frozen dark threshold 65, width 40..95, height 40..100,
  aspect ratio 0.65..1.4, circularity >=0.55 and >20 grayscale motion in >=2%
  of the candidate box. Search ROI is the previous explicit annotation. No
  parameter optimization on selected labels.
- **YOLO**: not run. Ultralytics is not installed and the workspace contains
  pose-TCN checkpoints/tensors, not local ball-detector weights. No weights or
  packages were downloaded. The official COCO configuration includes `sports
  ball` (index 32), not a medicine-ball-specific class; support for this dark
  medicine ball is therefore unproven. See [official COCO documentation](https://docs.ultralytics.com/datasets/detect/coco)
  and [OpenCV tracking tutorial](https://docs.opencv.org/4.12.0/d2/d0a/tutorial_introduction_to_tracker.html).

| Method | Development returned boxes | Audit-test returned boxes | Precision / Recall / center error |
|---|---:|---:|---|
| Template | 14/18 | 24/36 | Pending human labels |
| CSRT | 18/18 | 36/36 | Pending human labels |
| Shape/motion | 1/18 | 2/36 | Pending human labels |
| YOLO | Not run | Not run | Not available |

These are raw output counts, **not tracking coverage against visible truth**.
CSRT's curves look more continuous and sampled boxes often follow the ball,
but drift/box-size bias and inaccurate centers need annotation to quantify.
The shape method has many abstentions: hand overlap and background connections
invalidate clean dark circular contours; near the apex, low motion also limits
the method. Template appearance changes still leave gaps. No ranking by accuracy
is claimed and no production method has been replaced.

## Human annotation: required next action

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_ball_evaluation.py annotate --experiment outputs/ball_evaluation/20261029T072959Z-e5999590 --reviewer YOUR_NAME
```

The desktop GUI shows raw frames only (no prediction overlay or prefilled box):

- `b`: visible; draw a tight full-ball bounding box, Enter confirms.
- `p`: partially occluded, but full-ball extent can be located reliably; draw
  the full extent consistently, not just the remaining visible fragment.
- `n`: no localizable visible ball; no box. This is an image-detection negative,
  not proof the physical ball is absent or missed the target.
- `u`: position/extent uncertain; no invented box. Excluded from accuracy metrics.
- `q`: save progress and quit. Cancelling a box becomes uncertain.

Each completed frame writes a new immutable JSON snapshot in a unique annotation
session. The final file is `labels_054.json`. To resume, append
`--resume <path/to/last/snapshot.json>` using the same reviewer. For a corrected
session, begin a fresh session or resume a prior snapshot; existing labels are
never overwritten. The GUI was implemented but not operated by a human here.
Do not copy prediction boxes into the labels. Prefer a second reviewer for
occluded/ambiguous examples and annotate before viewing candidate comparisons.

After all frames have been explicitly labeled:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_ball_evaluation.py evaluate --experiment outputs/ball_evaluation/20261029T072959Z-e5999590 --labels PATH_TO_labels_054.json
```

This rejects missing/duplicate frames, non-human source declarations, invalid
boxes, video/experiment identity mismatches and changed prediction locks. Human
attribution is a provenance contract, not a machine guarantee of independence.
An uncertain label counts as completed but is excluded, with its count reported.

## Fixed metrics

Single active ball, maximum one candidate per frame. Match threshold is IoU >=0.5.
A wrongly localized box on a positive frame is both FP and FN; a detection on an
explicit not-visible frame is FP. Report Precision=TP/(TP+FP), Recall=TP/positive
frames. Undefined denominators remain blank, not zero.

Tracking coverage is returned boxes / human-positive visible-or-partial frames,
regardless of IoU, and must be read alongside Recall. Center error is Euclidean
pixel distance on ALL human-positive frames with a returned box, including
mislocalized ones; additionally report matched-only center error to reveal
survivorship bias. Report sample/TP/FP/FN counts, uncertain exclusions and separate
visible/partial strata, for development and audit-test separately. Sparse frame
labels do not establish full-sequence track identity or continuity accuracy.

The evaluator generates `metrics.csv`, human/predicted center plots, per-method
box-comparison sheets, and failure-frame JSON lists with missed/false/mislocalized
detections. Actual human-versus-model artifacts cannot exist before annotation.

## Existing artifacts and contact interpretation

The experiment contains `frames/`, a blind `annotation_sheet.png`, frozen
`predictions.json`, `prediction_lock.json`, `method_status.csv`,
`candidate_comparison.png` and `candidate_trajectories.png` (predictions ONLY).
Do not show these prediction overlays to the annotator before labeling.

`retained_contact_evidence.csv` preserves the Phase 4B method's result instead of
using unlabelled output frequency to choose a new contact detector. Rep 1/2/3
remain Possible Contact near frames [79,90), [134,145), [189,198). Their overall
validity remains Unverified. No new human contact observations were supplied.

Detection localizes a candidate image object; tracking associates candidates over
time. Proximity/overlap supplies Possible Contact; it does not supply Confirmed
Contact. Image vertical reversal alone is consistent with a gravity-driven apex.
To distinguish impact, review approach/separation, a localized velocity change
beyond tracking uncertainty, target motion/deformation and synchronized visible
contact evidence where available. Even those cues can be ambiguous from this
edge-on view. Ball boxes alone cannot create reliable contact ground truth.
Never label a missed detection or departure from frame as a Miss.

## Decision and compatibility

Await human labels before deciding whether CSRT actually improves the baseline
or whether a small pretrained detector is worthwhile. If CSRT tracks reliably
on annotated frames, a learning detector may be unnecessary for this fixed shot;
different cameras and occlusion may still need re-detection. A pretrained COCO
ball detector is a possible future comparison, not a demonstrated improvement.

179 automated tests pass, including metric denominators, FP+FN for mislocalization,
missing/uncertain annotations, prediction-label rejection and split uniqueness.
New files: `src/hyrox/exercises/wall_ball_evaluation.py`,
`src/run_ball_evaluation.py`, `tests/test_ball_evaluation.py`. No shared Pipeline,
Pose Cache, geometry, segmentation or validity code was edited. No AQA, camera
correction implementation, training, commit or push.
