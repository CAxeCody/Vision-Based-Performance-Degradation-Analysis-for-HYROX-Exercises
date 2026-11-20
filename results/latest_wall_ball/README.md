# Latest Wall Ball result snapshot

This is the current v3 model and the latest model-only demonstration, not a history of runs.
Raw videos, pose caches, Penn Action, previous checkpoints and previous rendered videos are not included.

## Open these first

- [Annotated video](example/annotated.mp4): English depth scoreboard and raw MediaPipe skeleton.
- [Preview](example/preview_9.png).
- [Per-repetition predictions](example/validity.csv) and [rep features](example/wall_ball_repetitions.csv).
- [Training curves](model/training_curves.png), [confusion counts](model/confusion_counts.csv), and [configuration](model/config.json).
- [Current checkpoint](model/semantic_mlp_seed5810_final.pt) and [labeled feature dataset](model/dataset.csv).

## Model inputs

For a selected side, depth = (hip_y - knee_y) / length(shoulder - hip), using pixel
coordinates (image y increases downward). It is a 2D proxy, not camera correction.
Around each existing squat bottom (+/- 0.20 seconds), choose the side by valid
coverage then visibility. Require at least 80% finite depth observations and a
finite three-frame interval. Inputs are p10, median, p90, maximum three-frame
median, mean, and standard deviation. Standardize using training-only statistics.
Visibility selects usable evidence; it is not a seventh input feature.
Knee/hip angles, angular velocities and ball trajectories are not MLP inputs.

The 107-parameter network is 6 -> 8 -> 4 -> 3 with ReLU and dropout 0.1.
Green means sufficient depth; yellow means acceptable but borderline; red means
insufficient depth. Missing evidence is separately Unverified. The decoder uses
the documented 0.03 red/yellow score margin, calibrated using prior human review.

## What these results establish

147 training reps: 129 green, 9 yellow, 9 red. The 10-rep holdout is green-only;
it cannot establish red/yellow generalization or cross-subject performance.
The current weights use prespecified seed 5810. Curves/tables retain the same
version's three seeds (5810/5811/5812); they are not three historical model versions.
Training settings: 400 epochs, class-balanced cross entropy, AdamW learning rate
0.005, weight decay 0.001, gradient clipping 5, training-only mean/std.
Full local data-assembly scripts require historical caches and are not shipped
as misleading standalone training commands. The final feature dataset and recipe
are provided; inference requires only the current checkpoint and a new video.

The demonstration contains 17 accepted candidate reps, all predicted green,
without human corrections. One final incomplete cycle was excluded by unchanged
segmentation. The example was not added to training. These are depth predictions,
not measured accuracy: no independent labels are supplied for this video.
All full-rep validity results remain Unverified because target-contact evidence
is absent. Display text Fully Valid / Borderline Valid / Invalid is scoped to
SQUAT DEPTH. Camera bias and mixed-person pose errors remain limitations.

The MP4 is a silent MPEG-4 Part 2 analysis copy. Download it if browser preview is
unsupported. All CSVs, weights, video and preview bytes match original outputs.
JSON exports redact absolute local paths; the publication manifest records both
original and exported hashes. Historical paths in manifests describe provenance,
not files required for a new run.

## Run on your own video

From the repository root, after creating a Python environment:

```powershell
python -m pip install -r requirements-validity.txt -r requirements-visualization.txt
python src/run_wall_ball_assessment.py --video path/to/video.mp4 --depth-checkpoint results/latest_wall_ball/model/semantic_mlp_seed5810_final.pt --view-reviewed --overlay-video
```

Use --view-reviewed only after checking the camera view and target-person identity.
The pipeline writes a new versioned output, reuses a matching raw pose cache when
available, and otherwise runs MediaPipe. Existing common schemas and segmentation
are unchanged. No TCN or AQA is enabled.
