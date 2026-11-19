# Lunge yellow/green pilot — 2026-11-19

**This model has no red class.** It learns only the user's yellow/green labels.
The agreed red annotation rule is: at the true lowest point of a lunge, the rear
knee is clearly visibly not touching the ground. A mid-descent frame is not a
negative repetition. This is a human annotation rule, not an implemented automatic
ground-contact detector. No red score is fabricated; `depth_score_red` is empty.

## Open first

- `training_and_confusion.png`: training losses and primary-seed confusion counts.
- `model/lunge_depth_mlp.json`: preselected primary seed 5810 checkpoint.
- `model/metrics.json`, `model/predictions.csv`, `model/excluded_samples.csv`.
- `model/labeled_dataset.csv`: all input rows, including excluded rows.
- `split_and_review_plan.json`: source grouping, review scope and exclusions.
- `example/annotated.mp4`: silent training-source demonstration, not a new test.

## Data and exclusions

The user workbook has 66 annotations across 15 videos, including 58 complete cycles.
There are 52 green, 4 yellow, 1 red and 1 unverified labels among complete cycles.
Original times/labels are preserved in `manual_annotations.csv`; the source workbook
SHA-256 is recorded in `annotation_source.json`. The workbook itself was not edited.

The six-feature bottom-context extractor accepts 32 complete samples: 29 green and
3 yellow. The sole red at sl10 0.01 s lacks the required pre-bottom 0.20 s context;
one yellow (sl13 rep3) has insufficient bilateral observations. Neither is relabeled.

Assistant inspection of the 32 accepted bottom screenshots additionally excludes:

| Video / manual rep | Human label | Reason |
|---|---|---|
| sl6 / 1 | green | Observed skeleton belongs to standing background person |
| sl10 / 8 | yellow | Rear ankle assignment ambiguous at overlapping foreground/background shoes |
| sl10 / 9 | yellow | Rear ankle falls on background person's shoe |

These are feature-quality exclusions, not corrections to human movement labels.
The check samples bottom screenshots, not every context frame, so residual pose
contamination is possible. 29 samples remain. The split is fixed before model fitting:

| Split | Green | Yellow | Red |
|---|---:|---:|---:|
| Train | 23 | 1 | 0 |
| Validation | 2 | 0 | 0 |
| Test | 3 | 0 | 0 |

Whole clips remain in one split. Similar filming contexts are conservatively grouped;
all indoor-gym clips sl11/sl13/sl14 remain in test. Subject IDs are unknown, and
independence of all source edits is not established. This is not a verified
cross-subject benchmark. No usable yellow exists outside the sl10 training source.

## Fixed training and results

NumPy MLP 6→8→4→2 (102 parameters), ReLU/dropout 0.1, inverse-frequency weighted CE,
full-batch AdamW lr .005, weight decay .001, training-only standardization,
400 fixed epochs. Seeds 5810/5811/5812 are all retained; primary 5810 is not selected
by held-out performance. All three final checkpoints fit 23/24 training labels,
2/2 green validation and 3/3 green test labels. A trivial always-green model also
gets all green holdout samples correct. These results establish a running pilot,
not reliable binary discrimination or any red detection ability. No holdout macro-F1
is reported because yellow has no holdout support. Scores are uncalibrated.

## Reproduce

From the repository root, write to a new output directory:

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/train_lunge_depth_mlp.py --dataset results/latest_lunge_binary/model/labeled_dataset.csv --output outputs/models/lunge_yellow_green_reproduction --task yellow_green
.\.venv-hyrox\Scripts\python.exe -B src/run_lunge_assessment.py --video data/sandbag_lunges/sl1.mp4 --depth-checkpoint results/latest_lunge_binary/model/lunge_depth_mlp.json --view-reviewed --overlay-video
```

Only use `--view-reviewed` after checking target-person alignment and suitability
of the view. Existing baseline segmentation and common validity remain unchanged.
The current baseline misses repetitions; an unobserved repetition cannot be scored.
The binary model can call an unseen red example yellow/green because it has not
learned red; do not deploy it as a ground-contact or Valid/No Rep classifier.

Validation: 76 passed, 2 skipped; binary reload/semantics, missing red scores,
training-only scaling, group leakage and silent video export are covered.
Next data need: independently sourced, observable yellow examples; red examples
with valid bottom context if three-class training is later resumed. No artificial
mid-descent negative labels were added.
