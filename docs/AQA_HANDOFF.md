# Wall Ball AQA and the sandbag lunge adapter

Start with the [measured results and feedback](../results/wall_ball_aqa/README.md). Wall Ball uses timestamps and per-rep pose measurements to locate a change and suggest a moment to replay. For sandbag lunges, the reusable piece is the within-set comparison. The depth model, phase events and feedback wording belong to the individual exercise.

## Reproduce the numerical example

From the repository root, with Python 3.10 or 3.11:

```shell
python -m pip install -r requirements.txt
python src/run_aqa.py --exercise wall_ball --analysis-dir results/latest_wall_ball/example --review-config results/wall_ball_aqa/view_review.json --output-root outputs/aqa
```

The command reads the shipped frame and rep exports. It uses the saved view review for that recording and run. It needs neither a raw video nor an Ollama service. Open `report.html` in the directory printed by the command. `metrics.csv` contains one row per rep. `findings.csv` explains each metric comparison and identifies the source frames. The [assessment protocol](AQA_REVIEW.md) defines the twelve features and their availability checks.

## Where the methods live

| Component | What to reuse or adapt |
| --- | --- |
| [Comparison engine](../src/hyrox/aqa/core.py) | Reuse `Metric`, `compare` and `trends` for another exercise. Pass one recording and comparable group at a time. |
| [Wall Ball metric extraction](../src/hyrox/aqa/wall_ball.py) | Reference implementation for units, observation coverage, sensitivity to smoothing and source frames. The [Wall Ball input reader](../src/hyrox/feedback/io.py) specifically validates Wall Ball tables. |
| [Sandbag lunge assessment](../src/hyrox/exercises/sandbag_lunge_assessment.py) | Cody's existing code already identifies the leading leg, computes temporal measures and sets `eligible_for_trend`. The [lunge entry point](../src/run_lunge_assessment.py) exports `lunge_temporal_features.csv` and a same-leg summary. |
| [Wall Ball coach](WALL_BALL_COACH.md) and [notebook](../demo/README.md) | Optional video and local-model layer. The numeric comparison can run independently. The coach checks candidate visual evidence against the recording before producing a replay cue. |

## First lunge experiment

1. Join `lunge_temporal_features.csv` to the shared repetition boundaries and the lunge feature table by run, video, exercise and Rep ID. Within a reviewed camera view, form separate groups for the left and right leading legs. Retain exclusions and missing evidence.
2. Start with one metric, such as ascent time in seconds. Set a meaningful repeatability tolerance for that metric using reviewed lunge development clips. A depth label is a separate observation.
3. Supply the engine with ordered rows carrying `rep_id`, `eligible`, `blocked_reasons` and a `metrics` dictionary. For each metric supply `value`, `stable`, `reason`, `coverage`, `start_frame` and `end_frame`. Keep unavailable values as `None`. The engine accepts explicit reference Rep IDs and requires at least three usable references per metric. Its early/late trend uses three usable reps from each end of the group.
4. For each review candidate, show the reference and target rep, their values and the time interval to replay. Check on held-out video whether reviewers can see the reported timing change. A difference outside the reference band identifies a review candidate; interpreting fatigue or expert quality would require additional labels.

The current `run_aqa.py` CLI supports Wall Ball. A lunge adapter can call the comparison engine directly while reusing the existing segmentation and export schemas.
