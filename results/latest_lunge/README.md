# Latest Sandbag Lunge snapshot

A single entry point for the current model, demonstration and evaluation.

## Open first

- [Annotated video](example/annotated.mp4) and [preview](example/preview.png).
- [Training curves and confusion counts](model/training_and_confusion.png).
- [Current checkpoint](model/lunge_depth_mlp.json) and [model pointer](current_depth_model.json).
- [Reviewed feature dataset](model/labeled_dataset.csv), [predictions](model/predictions.csv), [metrics](model/metrics.json).
- [Detection baseline evaluation](evaluation/README.md).
- [Descriptive AQA report and video](aqa/README.md): same-leg comparisons, evidence gates and actual dataset inventory.

## Structure

```text
latest_lunge/
  README.md                    Entry and limitations
  current_depth_model.json     Selected model path and semantics
  publication_manifest.json    Retained-file hashes and provenance
  model/                       Model, labels, splits, training and predictions
  example/                     Full sl1 analysis and silent skeleton/depth video
  evaluation/                  Detection benchmark and pose-review evidence
  aqa/                         Descriptive AQA example, feedback and inventory
```

## What is trained

The fixed primary seed 5810 model is a 6→8→4→2 NumPy MLP for yellow/green depth.
Training: 23 green + 1 yellow; validation: 2 green; test: 3 green.
The green-only holdouts do not evaluate yellow discrimination; an always-green
baseline also gets them correct. No reliable generalization, red detection,
competition validity or physiological-fatigue claim is established.

Red is reserved for human-observed rear-knee non-contact at the true lowest point.
There are no usable red training examples, so this model has no red output.
Missing evidence is Unverified; yellow is a semantic class, not uncertainty.
The projected knee/ankle gap is not an automatic ground-contact detector.

`model/manual_annotations.csv` freezes the user's 66 records. Feature gates accept
32 complete samples, with three additional pose-assignment exclusions recorded in
`model/split_and_review_plan.json`. `evaluation/pose_review/` retains the evidence.
Labels are not changed to compensate for missing or incorrect skeletons.

`model/seed_summary.csv` and `model/seed_training_history.csv` retain all three
fixed-seed comparisons. Only the preselected main checkpoint is retained.
The sl1 demo is a training-source illustration. `evaluation/` contains a distinct
five-video detector benchmark with its frozen 21 annotations, not a second model.
Paths inside frozen execution manifests describe the original runs; current
entry points are the relative paths and commands here.

## Run from the repository root

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/run_lunge_assessment.py --video data/sandbag_lunges/sl1.mp4 --depth-checkpoint results/latest_lunge/model/lunge_depth_mlp.json --view-reviewed --overlay-video
.\.venv-hyrox\Scripts\python.exe -B src/train_lunge_depth_mlp.py --dataset results/latest_lunge/model/labeled_dataset.csv --output outputs/models/lunge_reproduction --task yellow_green
```

Only use `--view-reviewed` after checking target-person alignment and suitability
of the view. See [the unified lunge guide](../../docs/SANDBAG_LUNGES.md) for every file.


Video display reuses Tianyue's `wall_ball_overlay` ScorePanel, skeleton and bottom-frame counter. The panel is configured for lunge depth; Wall Ball defaults are preserved. Install `requirements-visualization.txt` for Pillow. Lunge features/checkpoints remain exercise-specific; red is not trained.
