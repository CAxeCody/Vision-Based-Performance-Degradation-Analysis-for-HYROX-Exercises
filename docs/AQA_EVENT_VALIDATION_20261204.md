# Wall Ball event-evidence pilot: actual results

Date: 2026-12-04. Status: software and frozen comparison complete; independent
human event-timing and coaching-quality validation pending. This is not a completed
AQA accuracy study or proof that the suggestions improve exercise performance.

## Data and split

The initial four publisher-linked recordings were retained. Five additional public
YouTube recordings were acquired without login/cookies, each capped at 60 MiB.
All nine originals remain local. The selected pilot uses three original upload
groups, with static crops recorded before model comparison:

| Source | Role | Selected derivative | Shared candidate reps | Reviewed targets |
| --- | --- | --- | ---: | --- |
| [Vintage CrossFit teaching](https://www.youtube.com/watch?v=jSHkpVKFTeU) | Development teaching | 180-195 s receive sequence | 3 | 1, 2; reference 3 |
| Same original upload | Development teaching | 145-160 s rise/arm sequence | 6 | 3, 5; reference 2 |
| [John Konye Karen](https://www.youtube.com/watch?v=zH8Lfk4jgH4) | Development workout | 7-280 s, fixed oblique-side crop | 145 | 20, 70, 135; reference 7 |
| [Sergio Briceno Karen](https://www.youtube.com/watch?v=jphzK1A2wOA) | Prospective evaluation | 14-289 s, fixed side/oblique crop | 146 | 19, 35, 67, 100, 120, 134; reference 6 |

There are **13 target comparisons**, seven development and six prospective,
across four derivatives and three original-upload groups. The three-rep and
six-rep teaching derivatives stay together in development. Reference reuse is
not counted as extra independent target samples. The 145/146 outputs are candidate
repetitions from truncated clips, not manually validated counts or valid reps.

Source hashes, crop coordinates, half-open original frame ranges and decoded PTS
maps are in `outputs/aqa_events_20261203/clips/`. PTS were checked for monotonicity
and near-constant frame steps. Source speed is plausible from footage/visible
clocks but not metrologically calibrated. An earlier teaching crop was excluded
before inference because the body outline was clipped. Cropping preserved the
newly selected source body; no camera correction or tracking change was applied.

This proves within-recording split isolation. It does not prove cross-subject
generalization, exhaustive deduplication against all prior screen recordings, or
absence of public-video overlap with the pretrained vision model's training data.
The aspirational 5-10 eligible recording / 50-100 annotated-rep pilot is not yet met.

WBWEB08 is a short, captioned front-view recording with unresolved editing/speed;
WBWEB09 is an 18:37 edited tutorial containing several workout views and clock
resets. They have not entered this benchmark. WBWEB09 was acquired on Dec 4; its
legacy acquisition helper retained a Dec 3 date literal in the original manifest.
This documentation corrects the date without rewriting that frozen record.

## Development findings and changes

The original sparse selector reports `normal_return_wait` on all seven selected
development cases. That is a model interpretation, not seven verified correct
judgments. A teaching receive sequence visibly includes upright ball-held frames
before descent, which this general summary misses.

The first event prototype also had two definition/context problems:

1. With only 0.65 s before the shared rep start, a window could begin with the ball
   already in the hands. No method can recover a visible catch from omitted frames.
2. Binary upright/bent and front/above-head states identify coarse posture
   crossings, not exact descent or arm-motion onset. Naming these as onsets would
   mislead downstream timing interpretation.

V3 uses 1.5 s pre-context for every visual arm, retains the shared rep boundaries,
anchors the target cycle to its existing bottom, and names posture proxies
explicitly. It also locates consecutive sampled upright/ball-hand-overlap spans
without claiming continuous control, intent or a technique fault. Earlier results
and protocol code remain preserved. The context change was chosen on development
sources; the prospective recording had no model output at protocol freeze.

## Frozen comparison

`protocol_lock_v3.json` records code hashes, exact prepared cases, source roles,
the local model identity and frozen settings before prospective execution.
Model: Qwen3-VL 4B instruct, digest
`84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.
Temperature 0, seed 5810; no training or checkpoint selection.

All arms use the same target/reference reps. Visual arms receive the same expanded
source interval. Dense includes all sparse samples. Frame-state calls see one
original frame at a time, without temporal context, pose metrics or human labels;
identical frame predictions can therefore be reused without giving sparse
aggregation additional context.

| Arm | Development outputs | Prospective outputs | What this establishes |
| --- | --- | --- | --- |
| Deterministic feature description | 7 descriptions | 6 descriptions | Frozen measured differences; no image-derived catch claims |
| Current sparse selector | 7 normal-return interpretations | 6 normal-return interpretations | Actual model output, not classification accuracy |
| Sparse frame-state aggregation | 20/42 proxy slots; 7/7 structurally accepted cases | 12/36 slots; 4/6 accepted cases | Many unresolved proxies; two prospective cases rejected for receive-after-release inconsistency |
| Dense frame-state aggregation | 33/42 proxy slots; 7/7 accepted cases | 29/36 slots; 6/6 accepted cases | More retained proxies under the same state method and interval |

Each target has six possible event slots. The categorical method deliberately
leaves bottom unresolved. No new corrective action was emitted by any arm.
Structural acceptance and proposal coverage are **not event accuracy**.

On the reserved recording:

| Coarse proxy | Sparse retained / 6 | Dense retained / 6 |
| --- | ---: | ---: |
| Ball separation to apparent hand overlap | 4 | 6 |
| Upright to visibly bent | 2 | 5 |
| Bottom | 0 | 0 |
| Bent to near-upright | 1 | 6 |
| Hands front to above head | 3 | 6 |
| Apparent overlap to ball separation | 2 | 6 |

For the **same 12 event slots** returned by both methods, mean bracket width is
0.250 s sparse and 0.083 s dense. Narrower brackets describe sampling resolution;
they could be narrowly wrong. Timing MAE, issue precision/recall, supported-advice
rate and coaching benefit remain unmeasured because independent labels are absent.

## A concrete source audit

Teaching receive Rep 2: dense aggregation proposes a +0.97 to +1.17 s interval
from apparent ball/hand overlap to bent posture. The existing sparse selector
still says normal return waiting. Original frames 5582/5586/5589 show the return
and apparent receipt; later frames 5619/5625/5629 show near-upright posture and
then clear bending. These correspond to derivative frames 182/186/189 and
219/225/229, retained with hashes in the audit.

An assistant visual preannotation marks broad receiving [182,189] and descent
[215,225] intervals. It is explicitly nonexpert, has seen predictions, and is
**excluded from official human-ground-truth evaluation**. This audit supports
replaying a post-receive interval. It does not prove an unnecessary pause,
fatigue, a technique error or that the athlete should squat faster.

## Review artifacts and tests

- `outputs/aqa_events_20261203/summary_v3/index.html`: pilot summary and review links.
- `summary_v3/proposal_counts.png`: actual prospective proposal counts.
- `summary_v3/case_results.json`: every case, withheld output and observation.
- `summary_v3/audit/receive_and_descent.jpg`: source-frame example.
- `summary_v3/audit/assistant_preannotations.json`: attributed preannotations.
- Each `prepared_v3/.../annotate.html`: prediction-blind frame annotation tool.
- `tests_installed_v3.xml`: **383 passed, 0 failed, 0 skipped**; 14 existing
  Matplotlib/Pyparsing warnings. These are software tests, not algorithm accuracy.

The annotation page and result figure were visually inspected. The installed
change consists of five optional event modules, one entry point, one test file
and documentation. All 118 preexisting source/test/document files match their
pre-installation hashes; five newly extracted pose caches match their frozen
receipts. Existing shared schemas, segmentation and default coaching behavior
were not changed. No commit, push, model training or original-result overwrite.

## Remaining work

Obtain prediction-blind human event intervals on a small subset first, then expand
source coverage and review the actual timing errors and false observations.
Ask qualified reviewers separately whether any proposed cue is appropriate and
useful; factual timing agreement alone cannot answer that. Investigate systematic
posture-proxy/onset bias and identity/occlusion failures on development data.
Do not tune against these prospective results. Any later design iteration needs
a new evaluation recording or an explicitly separate prospective extension.

The full AQA evaluation goal remains active. Human event annotation, expert advice
review, broader robustness and any claimed performance-degradation validity are
not complete.
