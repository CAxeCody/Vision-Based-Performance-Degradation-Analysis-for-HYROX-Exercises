# Grounded feedback v2.2

This optional feedback revision addresses a known local-model failure: correct numbers
were accompanied by incorrect explanations (time lag described as height; video start
time described as repetition duration). It changes neither pose estimation, segmentation,
depth MLP, validity, nor the shared frame/rep schemas.

## What changed

- Every measurement now has a formula, physical quantity, unit, source frame and immutable
  explanation. Wrist lag is the difference between **speed-peak timestamps**. It is not
  maximum height, a maximum joint angle, force, catch or ball-release timing.
- The model selects a fact **ID**. Code resolves the number, unit, definition and frame;
  these are no longer fields the model can mistype or paraphrase. The report explicitly
  identifies them as program-computed facts, not LLM measurements.
- Start timestamps and durations are separately supplied. Half-open boundaries are retained.
  `descent_s` is described as the **segmented start-to-bottom interval**: standing, receiving
  and boundary effects may be included. It does not measure active descent or a pause.
- The model may add a specific, conditional **review cue**, citing supplied facts, a Rep ID,
  and an applicable coaching source. It has no authority to prescribe a desirable lag,
  faster motion, fatigue diagnosis or valid-rep verdict from these proxies.
- Image observations occupy a separate field and must cite frames actually present in
  the contact sheet. Their correctness still requires visual review.
- Failed claims are withheld from the recommended output. The complete original JSON is
  retained, with rejection reasons. There is no silent repair, retry or template substitution.
- Full-sequence descriptive context helps prevent first/middle/last examples being
  mistaken for a monotonic progression. Early reps are not expert-quality references.
- Supplied phase differences compare selected reps with the first selected rep, explicitly
  as a descriptive reference. This can locate which segment accounts for a duration
  change without claiming that the reference movement is better.
- Free-text cues may mention cited Rep IDs but may not introduce numerical measurements;
  those are displayed from the referenced facts. This reduces unit and timestamp errors.

The guarantee is intentionally narrow: the **displayed metric definition** is resolved
by code from the immutable facts. Free-language advice is not proven correct by a type check or keyword
guard. Passing the gate means eligible for review, not expert-approved coaching.

## Repeat the same-video development check

```powershell
python src/run_wall_ball_feedback.py --revise-feedback-run <previous-feedback-run>
python src/run_local_feedback.py --run-dir <new-grounded-v2-run> --condition all
```

For a smaller, explicitly requested phase-comparison task on the same frozen inputs:

```powershell
python src/run_wall_ball_feedback.py --revise-feedback-run <previous-feedback-run> --focus-phase-review
python src/run_local_feedback.py --run-dir <new-run> --condition video_plus_evidence
```

This variant retains the same images and Rep IDs but limits numerical inputs to duration,
start-to-bottom, bottom-to-extension and their supplied comparisons. It is a different
task variant, not an independent test or a controlled estimate of model accuracy.

The first command makes a new versioned directory containing byte-identical source
evidence, signals, clips and contact-sheet images. It does not rerun MediaPipe or change
any measurement. Request hashes and the legacy requests are verified before reuse.
The first/middle/last selection remains fixed. A `revision.json` records provenance.

Normal new evidence runs default to v2.2. `--protocol legacy_v1` remains available for
reproducing the historical contract; stored v1 results still use the v1 auditor.

Each v2 model execution also writes `screened_feedback.json` containing accepted-for-review
claims and withheld claim indices/reasons. `response.json` always contains the unedited
model output. `comparison.html` collapses rejected claims rather than presenting them as
recommendations. No expert quality scores are produced.

This is a **development regression on a known failure video**, not held-out validation of
model generalization or coaching effectiveness. The model, seed, decoding settings and
image bytes should be held fixed while evaluating this protocol change. Independent video
and expert review are still required before claiming useful technique corrections.

The intermediate v2 attempt required the model to copy all fact fields and exact wording.
On the development video it stopped the original height/time and timestamp/duration
confusions, but still cited wrong metric frames and shortened required explanations.
Those claims were withheld and the original responses retained. v2.1 removes redundant
copying rather than weakening the numerical checks or silently repairing model text.
v2.2 adds explicit phase-comparison questions and rejects assertions that comparison
evidence is missing when it was actually supplied. The optional compact variant reduces
irrelevant quantities; it does not add new pose or ball measurements.

## Same-video development results, 2026-11-19

All trials used the original `cdbfc8...` video evidence, the same three contact sheets
(Reps 1, 9, 17), Qwen3-VL 4B Instruct with the same model digest, seed 5810 and temperature
0. Eight local calls were made across four deliberate development variants. There were
no automatic retries or hidden replacement responses.

| Variant | Actual result |
| --- | --- |
| v2 typed copying, three conditions | Original height/time and timestamp/duration confusions did not recur. Evidence-only and combined responses still copied wrong frames and shortened the required fact explanation; those claims were withheld. |
| v2.1 fact IDs, three conditions | Combined and evidence-only responses selected valid facts but offered no review cues. Image-only responses repeated numbers in unrestricted prose, violating the contract; these were withheld despite the duration numbers themselves being correct. |
| v2.2 explicit phase question, combined | No cues. The model falsely said comparison facts were absent for Reps 9 and 17. The new availability check flags both; the original responses/audit remain alongside the updated audit. |
| v2.2 compact phase question, combined | Two concrete review cues for Reps 9 and 17, with correct phase comparisons. Both raw claims remain withheld: missing primary citation in the evidence list and numeric prose in a visual field; Rep 17 also cites source frame 912, absent from its contact sheet. Rep 1 was omitted. |

The final model's useful idea was to review the start-to-bottom interval. Rep 17 lasts
2.1667 s versus Rep 1's 1.8000 s; start-to-bottom increases from 0.7667 to 1.1000 s,
while bottom-to-extension is 0.5000 s in both. Thus the additional measured time is
mostly before the detected bottom. This supports replaying 29.30–30.40 s alongside
0.50–1.27 s. It does **not** establish a slow descent, poor leg drive, fatigue, an
unnecessary pause or a desirable speed change. Ball-return time and boundary placement
remain plausible explanations requiring separate review.

The compact model output is not automatically accepted as coaching. A separate
nonexpert evidence review distinguishes the supported comparison from its incorrect
provenance/field usage. No model text was edited into an apparently successful response.
The full test suite passed **317 tests**; this is software validation, not advice accuracy.

Local final run:
`outputs/wall_ball_feedback/1124d527a0f4ac0f/20261119T193534Z-grounded_v2_2-5de7d5a0/`

`review.html` contains the development outcome, exact model cues, phase table and visual
evidence. `nonexpert_review.json` records the evidence review. The unedited response is
under `llm_runs/video_plus_evidence/20261119T193534Z-046385b4/response.json`.

Do not claim validated coaching improvement from this known-video development exercise.
The remaining bottleneck is following evidence/provenance instructions and establishing
which observed differences actually deserve a technique change.

## Sources

The existing source catalog remains unchanged. CrossFit's
[Functionality and Wall Ball](https://www.crossfit.com/essentials/functionality-and-wall-ball)
connects the returning ball with the next squat. It motivates inspecting that transition;
it does not establish that a particular measured interval or lag is incorrect. General
coaching guidance must not be turned into a numerical threshold without validation.
