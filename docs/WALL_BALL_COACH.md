# End-to-end Wall Ball coaching review

The recommended local entry is `src/run_wall_ball_coach.py`. It connects the
existing shared pipeline, depth MLP, optional reviewed evidence, AQA measurements,
local vision review and a replay page. It does not change shared CSV schemas,
segmentation parameters, other exercise modules, or the raw pose cache.

## Run from a video

Use the existing Python environment. The optional depth/video dependencies are
in `requirements-validity.txt` and `requirements-visualization.txt`. The local
model transport uses the Python standard library; no additional package is needed.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_coach.py --video "D:\path\wall_ball.mp4" --view-reviewed --overlay
```

`--view-reviewed` explicitly asserts that the target athlete and view have been
checked. Do not use it to conceal person switches. Without it the run still
exports measurements but withholds quality interpretation. For an interrupted
recording, use an attributed review config and separate comparison groups.

The depth model is resolved through the hash-checked
`results/latest_wall_ball/current_depth_model.json` pointer. Cached pose inference
is reused by the existing cache key; on a genuine cache miss the existing
MediaPipe implementation runs once. `--pose-cache <file.npz>` selects an explicit
cache and verifies its video identity. The pipeline does not use the old baseline
CSVs, a TCN, or an archive as input.

## Add the installed local model

Start the existing loopback-only service if it is not running:

```powershell
.\scripts\start_local_feedback.ps1
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_coach.py --video "D:\path\wall_ball.mp4" --view-reviewed --overlay --model qwen3-vl:4b-instruct
```

This uses the already installed model. There is no automatic download, cloud
fallback or model training. The service and requests stay on localhost. Missing
services/models are recorded as failed; deterministic measurements still export.
No template is presented as a successful model response.

## Preserve reviewed evidence and existing repetitions

```powershell
python src/run_wall_ball_coach.py --video "D:\path\wall_ball.mp4" --pose-cache "outputs\pose_cache\matching.npz" --analysis-dir "outputs\existing-analysis" --review-config "outputs\attributed-view-review.json" --evidence-reviews "outputs\depth-and-target-reviews.json" --overlay --model qwen3-vl:4b-instruct
```

- `--analysis-dir` uses the exact frozen repetitions; no new segmentation runs.
- `--review-config` is the AQA view/identity config documented in `AQA_REVIEW.md`.
  It must match both video hash and run ID. It cannot be applied to new Rep IDs.
- `--evidence-reviews` uses the existing validity review schema and exact
  bottom-frame anchors. It is separate from source-view review and expert AQA
  ground truth. No review file is silently selected from past runs.
- `--ball-run` or `--tracking-annotations` invokes the existing ball evidence
  integration. Without target evidence, full validity remains Unverified.
- Known excluded pose/boundary intervals appear as **Detection error** in the
  combined report and new overlay. Their skeletons are suppressed and their depth
  colors are excluded from displayed red/yellow/green counts. Original validity
  CSVs remain intact for audit; the coaching interpretation abstains.
- Optional `--ffmpeg <installed-executable>` produces H.264 and preserves the
  original audio when present. Without FFmpeg the overlay is silent MPEG-4 Part 2;
  use a local media player if the browser cannot decode it. The page also embeds
  the unchanged original video.

## What makes a suggestion grounded

1. Code computes all numbers from the shared exports with units, observation
   coverage, smoothing sensitivity, source intervals and same-view references.
2. It separates time before sustained knee flexion from flexion-to-bottom time.
   Neither is a manually observed catch or a direct force/fatigue measurement.
3. Before model execution, a fixed rule selects the largest measured departures
   from distinct categories, then control comparisons, up to `--max-visual-reps`
   (default 3). This is candidate selection, not a quality ranking. All reps still
   appear in the report. A model-selected subset is never described as all-rep
   visual analysis.
4. The model sees paired original image sheets with cell IDs, not full-rate video.
   Version 1.1 deliberately withholds source frame numbers, timestamps and numeric
   features from the model. It inspects ball/hand/body relationships only. The
   software maps its cited cells back to exact source frames; the user sees the
   timestamped version. This avoids asking a small visual model to interpret units.
5. Code checks identities, cited frames, allowed interpretations, contradictory
   timing claims and unauthorized numerical prose. The model's free text is kept
   for audit and never displayed as coaching. Mechanical acceptance is not proof
   of visual correctness; false qualitative selections remain possible.
6. A fixed cue library supplies a conditional practice action and a next check.
   No clear issue means no corrective instruction. A longer pre-flexion interval
   does not justify telling an athlete to squat faster.
7. Reviewed red depth findings can supply separate practice priorities. MLP-only
   findings require source replay. **Yellow remains acceptable but borderline**.
   These findings do not prove complete Wall Ball validity or an overall AQA score.

General cue principles come from [CrossFit's Wall Ball guidance](https://www.crossfit.com/essentials/the-wall-ball)
and [its movement description](https://www.crossfit.com/essentials/functionality-and-wall-ball).
These sources support general leg/hip-to-arm sequencing and receiving into a squat;
they do not validate model judgments, fixed timing thresholds or HYROX certification.

## Outputs and evaluation

Each execution creates a new directory under `outputs/wall_ball_coach/`:

```text
<video-id>/<run-id>/
  report.html                 original replay, validity table, paired evidence, cues
  manifest.json               source/cache/model/checkpoint/code provenance
  analysis/                   new shared exports OR separate frozen-run validity
  aqa/                        existing metrics, findings, blind issue-review sheet
  media/                      exact source-frame sheets
  model/                      frozen requests, raw replies, audits, model digest
  video/                      optional English depth scoreboard and skeleton
  coaching.json               measurements, conditional cues, abstentions
  coaching_review_blank.csv   independent support/specificity/actionability review
```

For independent review, watch the source first. The coaching sheet then gives two
opportunities per selected repetition, with the same target and reference. The
historical `condition` identifiers are `measured_explanation` and
`local_visual_suggestion`. These identify the planned comparison arms. Use
`feedback_type` and `correction_offered` to count the outputs actually shown.
An unavailable review, an abstention, an explicit finding of no clear difference,
and a request to replay an observed event remain distinct in the denominator for selected repetitions. Depth practice
cards appear separately in the report and fall outside this paired comparison.

`evidence_source` distinguishes pose measurements, a sparse image selector, saved
dense frame classifications and a combination of both visual sources. A saved
comparison can supply evidence with the live model disabled. Each row links to
the matching comparison in the same report, includes the displayed observation
and any action, and carries the coach report ID as well as the shared analysis run
ID. For an attached ascent review the row also contains the ascent observation.
A detection error suppresses the movement comparison for that target.

Reviewers enter yes/no/uncertain, their identity and relevant experience.
`supported` and `specific` apply to substantive observations or cues.
`actionable` and `unnecessary_correction` apply only to an explicit request to change
technique. The program writes `not_applicable` elsewhere. This value is excluded
from human ratings. Sheets made before these fields were added can be matched to
their original report to establish what the athlete saw. Issue evaluation is
documented in `AQA_REVIEW.md`.

Evaluate each reviewer's copy against the untouched sheet from the same report.
The scorer accepts a partial return, checks the frozen feedback text and report
identity, and counts a missing or uncertain rating separately. Its yes fraction
uses only decisive human votes. It also reports the number of eligible items,
the fraction receiving a decisive vote and the number of cues offered on all
selected targets. For an actual cue, `supported` asks whether the evidence
supports offering it; for an observation, it asks whether the observation is
supported. The fraction of unnecessary corrections is meaningful only among
actual cues with a decisive rating. Rater experience is self-reported. Raters
can see the evidence source on this sheet. The distinct blind event form is
used for timing.

```powershell
.\.venv-phase1\Scripts\python.exe src/evaluate_wall_ball_coaching_review.py path/to/coaching_review_blank.csv --review path/to/returned_review.csv
```

Only Wall Ball coaching is implemented. Other exercises retain the shared
pose/cache/geometry/features/schemas and can add their own AQA adapter, phase
definitions and source-backed cues. They must not inherit Wall Ball squat events.
