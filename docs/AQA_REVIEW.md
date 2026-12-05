# Multidimensional AQA review — Wall Ball first

This optional downstream module turns frozen Frame/Rep exports into localized movement
review candidates. It leaves segmentation, the depth MLP, validity decisions, raw pose
caches and the shared CSV schemas unchanged. The implementation uses existing Python,
NumPy and SciPy dependencies. Matplotlib is optional for PNG charts; HTML/CSV/JSON work
without it. No model or network service is required.

## What is assessed

The four dimensions are rhythm/phase allocation, motion-range consistency, projected
trunk motion, and knee/hip/wrist timing relationships. The output is a structured
assessment profile, not an expert-calibrated 0–100 score. A candidate means a change
worth reviewing, not a technique fault, a failed repetition, or fatigue.

The twelve metrics include cycle and phase durations, pre-flexion and flexion-to-bottom
intervals, robust knee/hip ranges, torso-lean excursion, normalized knee/hip progress
disagreement, and hip/knee and wrist/knee speed-peak lags. Every metric has a definition,
unit, original frame interval, coverage and availability reason in `assessment.json`.
Angular changes and timing remain dependent on viewpoint; they do not recover 3D angles.
Unsigned projected torso lean cannot identify spinal rounding or forward bending.

### Distinguishing a long interval from slow descent

The existing `start_frame` need not be the actual start of descending. It can include
receiving the ball or even a bad pose-derived boundary. We retain it and add a separate
diagnostic event: the first crossing of 10% of the observed knee-flexion range that
persists for three frames. At least 15 degrees of observed flexion and complete finite
support from start to bottom are required. This crossing is an operational proxy,
not manually annotated movement onset or ball-catch timing.

`start_to_bottom = pre_flexion + flexion_to_bottom`, with all terms computed in frames.
Comparisons to an actual reference Rep preserve that identity exactly. This lets us
locate the extra time without advising someone to descend faster merely because a
segmented interval grew longer.

## Comparison protocol and limitations

- Use only the selected side and raw observed values with required visibility >= 0.7.
  Do not interpolate missing evidence. Continuous missing runs longer than about 0.10 s
  invalidate range/progress features even when average coverage exceeds 80%.
- Reuse the existing feedback derivative/peak extractor. Compare 0.17, 0.23 and 0.33 s
  smoothing; peak/crossing features must exist at all settings and span at most two frames.
- Default references are the first three source-eligible reps **in each reviewed view/take
  group**. These are descriptive examples, not known-good technique. References are not
  scored against themselves. Fewer than three usable references for a feature -> Unverified.
- Review tolerance is the maximum of an explicit engineering floor, a relative floor,
  and three times the reference MAD scaled by 1.4826. All floors are exported. They are
  candidate-selection settings, not learned or expert-validated technique thresholds.
- Do not compare across camera pans, cuts, people or different recordings. Supply explicit
  groups for interrupted clips; one whole-clip group is appropriate only after review.
- Same-input ablations are `duration_only`, `multi_feature`, and `stable_multi_feature`.
  More flags do not mean higher accuracy. Sensitivity gating may remove values while
  leaving all candidate flags unchanged; that is an acceptable experimental outcome.
- First/last trends are computed only with at least six usable reps per group, using
  disjoint sets of three. A drift is not labeled deterioration without independent evidence.

High MediaPipe visibility is not a target-person guarantee. View/identity review is
necessary, and even reviewed clips may contain missed switches. Correct depth at the
bottom does not validate the full temporal interval surrounding that bottom.

## Run

From the repository root:

```powershell
python src/run_aqa.py --exercise wall_ball --analysis-dir results/latest_wall_ball/example --review-config results/wall_ball_aqa/view_review.json
```

The supplied review file must match the run ID and video SHA-256. Alternatively,
`--feedback-run <original-feedback-directory>` inherits its hashed prior view review
and exclusions. That convenience option does not add a camera-cut audit; for interrupted
videos use an explicit review config. Without reviewed source suitability, output remains
Unverified. `--reference-reps 1 2 3` selects explicit same-run reference IDs. Add a matching
`--video <original.mp4>` for original-video replay links; its hash must match the source.

Example review config (replace every identity with the actual source):

```json
{
  "video_sha256": "<source SHA-256>",
  "run_id": "<frozen run ID>",
  "reviewer": "<reviewer and source-review scope>",
  "view_reviewed": true,
  "exclusions": [{"rep_id": 5, "reason": "Target pose switched to bystander"}],
  "comparison_groups": [
    {"group_id": "take_a", "rep_ids": [1, 2, 3, 4, 5]},
    {"group_id": "take_b", "rep_ids": [6, 7, 8, 9]}
  ]
}
```

Groups must partition all source Rep IDs exactly. Excluded reps remain in outputs with
reasons. The command creates a unique directory under `outputs/aqa/`, containing:
`report.html`, `assessment.json`, `metrics.csv`, `findings.csv`, an optional PNG,
`human_review_blank.csv`, `evaluation.json`, and a provenance manifest. Inputs are hashed
before/after. Source files and prior experiments are never overwritten.

## Independent evaluation and next iteration

The blind review sheet contains only video/run/Rep identity, dimension, blank label,
reviewer and notes. Review original videos without seeing predictions. Use `present`
for a clearly review-worthy technique deviation in that dimension, `absent` when the
observable motion supports no such deviation, and `uncertain` when evidence is inadequate.
Ordinary pacing differences need not be technique problems. Depth colors are not AQA
ground truth. For expert coaching claims, obtain qualified independent review; at least
two raters and adjudication of disagreements are preferable.

Pass the completed sheet with `--reviews <csv>`. Evaluation checks exact source identity
and unique labels, reports precision, recall, F1 and decision coverage by dimension,
and keeps uncertain labels/abstentions separate. Overall-positive recall counts abstained
positives as missed; conditional recall is reported separately. No labels -> null metrics,
not fabricated accuracy. No automatic threshold fitting occurs.

For the next controlled experiment, freeze this code/config on development clips; reserve
new recordings for testing. Compare all three methods on the same reviewed reps and
report false alarms as well as misses. Tune thresholds only on development/validation
clips. Quality labels, adjacent reps and footage of the same recording must not cross
splits. Report athlete independence only when identity metadata supports it.

## Team interface and local language model

`hyrox/aqa/core.py` accepts ordered records with `rep_id`, `eligible`, `blocked_reasons`
and `metrics`. Each metric observation supplies value, coverage, stability, reason and
evidence interval; a `Metric` declares meaning, units and review tolerance. It contains
no squat-bottom rule. A lunge or sled adapter can use its own events/features, group its
records by continuous view, call `compare`/`trends`, and provide exercise-specific review
cues. Add that adapter, its tests and a CLI dispatch entry; common pose/geometry/export
modules do not change. Only Wall Ball is implemented in this AQA CLI today.

The existing local LLM remains an optional wording/visual-review experiment. This version
does not rerun it or allow it to invent quality criteria. `review_cues` includes canonical
facts, source intervals and conditional suggestions that can later be supplied to the
fact-ID protocol. Compare deterministic cues with LLM phrasing using independent review
of factual correctness, specificity, unsupported claims and usefulness. Mechanical schema
checks alone cannot validate coaching advice.

## Sources and applicability

- [CrossFit, The Wall-Ball Shot](https://www.crossfit.com/essentials/the-wall-ball):
  qualitative rationale for leg/hip-to-arm coordination and torso control. It does not
  validate our time thresholds or establish HYROX rule certification.
- [CrossFit, Functionality and Wall Ball](https://www.crossfit.com/essentials/functionality-and-wall-ball):
  receiving and repeated movement provide context for within-video consistency checks.
- [QEVD](https://arxiv.org/abs/2407.08101): supports evaluating feedback against observable
  events and their timing, not treating fluent text as a quality label.
- [BoT-Feedback](https://arxiv.org/abs/2610.06972): structured motion evidence and temporal
  comparison motivate the design. Its teacher/student and expert-label results do not
  transfer to our unlabeled 2D Wall Ball clips. Sources checked 2026-12-02.
