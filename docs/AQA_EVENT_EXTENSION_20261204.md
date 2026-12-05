# AQA event review: second prospective source and human review packet

This extends the frozen v3 pilot described in `AQA_EVENT_VALIDATION_20261204.md`.
The event estimator, local model, frame sampling, prompts and shared segmentation
were not changed after the first prospective recording was examined.

## Data and eligibility

Three 40-second excerpts were taken from the already downloaded public video
`https://www.youtube.com/watch?v=cn8bJnbW8bs` (WBWEB11): 15–55, 175–215 and
350–390 seconds. All three derivatives remain in one original-upload group and
the prospective evaluation split. The single athlete, fixed oblique side view
and visible clock make it a useful timing candidate. Source PTS were checked;
the on-screen clock approximately agrees with playback. This does not certify
every frame's visibility, subject identity across uploads or absence of editing.

The unchanged shared pipeline generated 19, 14 and 15 candidate segments. Before
model inference, a fixed policy selected two target candidates from each excerpt
and the second candidate as reference. Source-frame screening found three targets
that were ground pickups or rest movements rather than complete wall-ball cycles:

| Clip | Excluded target | Visible reason |
| --- | ---: | --- |
| WBWEB11_early | 15 | Bending to pick the ball up after rest |
| WBWEB11_middle | 11 | Ground pickup, followed by holding the ball |
| WBWEB11_late | 6 | Bending over and bouncing/dropping the ball during rest |

They are retained as **Detection error** records, not poor-technique labels.
No replacements were selected. The remaining targets are early Rep 7, middle
Rep 5 and late Rep 12; reference Rep 2 is used within each excerpt. The 3/6
exclusion count applies to this selected screening set, not all 48 candidates or
a dataset-wide segmentation error rate. No independent rep-count labels exist.

The prospective experiment now contains **nine target comparisons across two
upload groups**. Including the development pilot gives 16 target comparisons
across four groups. These are not cross-subject evaluation claims. Reuploads,
overlap with older screen recordings and pretrained-model exposure have not been
exhaustively ruled out.

## Frozen results

| Scope | Method | Passed structural checks | Retained proxy slots |
| --- | --- | ---: | ---: |
| WBWEB11 extension | Existing sparse selector | 3/3 | Not an event estimator |
| WBWEB11 extension | Sparse single-frame states | 2/3 | 8/18 |
| WBWEB11 extension | Dense single-frame states | 3/3 | 13/18 |
| Combined prospective | Existing sparse selector | 9/9 | Not an event estimator |
| Combined prospective | Sparse single-frame states | 6/9 | 20/54 |
| Combined prospective | Dense single-frame states | 9/9 | 42/54 |

Six possible event slots are counted per target, including bottom, which the
categorical-state estimator deliberately leaves unresolved. More returned
intervals are not higher accuracy. The same 20 slots returned by both event arms
have mean bracket widths of 0.255 s sparse and 0.088 s dense. Narrower sampling
brackets can still be wrong.

The existing selector returns `normal_return_wait` for all nine prospective
targets. Every arm produces zero corrective actions. Event timing accuracy,
issue precision/recall and coaching benefit remain unmeasured: independent human
event and expert-quality labels have not yet been received.

The sparse late WBWEB11 case was withheld because its **reference** sequence
failed ordering checks, which also removes target outputs under whole-case
gating. One check assumes arm-motion onset precedes release, but this estimator
actually measures a hands-above-head posture crossing. The latter need not
precede release. This rejection is therefore not proof of a perception error.
The case also has unresolved receive/release ordering. These outputs are preserved;
the semantic/gating issue is documented for a separate development iteration,
without changing the frozen test or selecting settings to improve this result.

## Five-event-check page

Open locally:

`outputs/aqa_events_20261203/human_review_five_v2/index.html`

The page contains five target cycles: WBWEB07 Reps 19 and 100, plus the three
eligible WBWEB11 targets. Each needs only two event brackets:

- **Ball received:** returning ball changes from separate to visibly supported
  or controlled in the hands.
- **Descent starts:** sustained lowering of hips/knee bending into this squat
  begins, rather than just a wrist movement.

It shows source frames without predictions, original-video timestamps, a cycle
locator, frame stepping, playback, uncertainty options and local JSON export.
The locator is derived from existing segmentation and is not a manual event label.
Receiving may occur before or during descent. Reviewers must not force an order.
Mark uncertain or invisible transitions honestly; no technique expertise is assumed.

This is a small curated pilot, not population sampling. Only attributed,
prediction-blind annotations enter independent timing evaluation. The user agreed
to review later; no human labels have been fabricated or entered on their behalf.

## Evaluate labels without rerunning the model

The new standalone entry point `src/evaluate_wall_ball_event_review.py` reads
saved comparisons, checks case identity/hash, rejects duplicate/unknown records,
and reuses `hyrox.aqa.event_review.evaluate_events`. It reports coverage, interval
gap MAE, midpoint MAE and bracket widths by event and source, plus the common
prediction subset. It never calls the local model or alters saved predictions.

After exporting `wall_ball_five_event_checks.json`, run from the project root:

```powershell
$experiment = 'outputs/aqa_events_20261203'
$first = Get-Content "$experiment/frame_states_v3_prospective_evaluation/WBWEB07_main.json" -Raw | ConvertFrom-Json
$evaluationArgs = @('--annotations', 'C:/path/to/wall_ball_five_event_checks.json', '--comparison-dir', $first.comparison_dir)
Get-ChildItem "$experiment/extension_wb11_v3/comparisons" -Filter '*.json' | ForEach-Object {
    $record = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
    $evaluationArgs += @('--comparison-dir', $record.comparison_dir)
}
.\.venv-phase1\Scripts\python.exe -B src/evaluate_wall_ball_event_review.py @evaluationArgs
```

Every evaluation writes a new timestamped folder. The command was exercised on
the actual blank packet and correctly returned zero human events and null timing
errors without model inference. This smoke check is not an annotated experiment.

## Source review and integrity

`outputs/aqa_events_20261203/extension_wb11_v3/summary/index.html` links the source
catalog update, eligibility evidence and frozen comparisons. Do not open model
comparison pages before contributing independent labels.

Twelve public sources are now catalogued across the original screening and this
update. WBWEB10 is a rear-view, multiple-athlete/cropped-leg challenge candidate;
WBWEB12 has a low camera and feet/lower legs out of frame. Neither was silently
included in the main timing evaluation. WBWEB08 has unresolved playback edits,
and WBWEB09 contains cuts/clock resets. Acquisition manifests are preserved;
the dated screening update records their current experimental roles separately.
Raw downloaded media remain local and are not committed or redistributed.

All **389 official tests passed** (14 existing Matplotlib/Pyparsing warnings).
The new evaluator has six tests. Twelve browser interaction checks cover the
review packet, reverse-interval rejection, uncertain/null handling, case switching
and export. Their dummy interactions were confined to an isolated QA browser and
never saved as real human annotation data.

All 118 preexisting source/test/document files and eight newly extracted pose
caches match their recorded hashes. Shared schemas, geometry, segmentation,
default coaching behavior and teammates' modules remain unchanged. No commit,
push, model training or historical-result overwrite was performed.

Independent event labels and separate qualified coaching review remain necessary
before claiming timing accuracy, useful corrective advice or action-quality gains.
