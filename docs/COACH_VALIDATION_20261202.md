# Wall Ball coaching validation — December 2, 2026

This is an end-to-end software acceptance run and a development regression on
known videos. It is not held-out coaching accuracy or evidence of training benefit.

## Delivered flow

Raw video / verified pose cache -> unchanged shared features and segmentation ->
depth MLP / explicit human review / optional ball evidence -> AQA measurements ->
optional local visual interpretation -> source replay, conditional cues and an
English depth scoreboard with raw skeleton. The full-frame/rep exports remain
unchanged. All known wrong-person intervals are displayed as Detection error.

Latest entry: `outputs/wall_ball_coach_visual_v2_20261202/index.html`.
Earlier numeric-prompt comparison: `outputs/wall_ball_coach_20261202/index.html`.
Run arguments, exact paths, model digest and file hashes are retained in each run.

## Real recordings

| Recording | Candidate reps | AQA eligible | Displayed depth results | Detection error |
|---|---:|---:|---|---|
| cdbfc8 | 17 | 17 | 17 green (MLP) | None |
| 259838 | 13 | 13 | 8 green, 4 yellow, 1 red (explicit owner labels) | None |
| 35da856 | 21 | 15 | 15 green after exclusions (owner labels) | 6, 7, 8, 9, 11, 12 |
| Original wall_ball1, with ball evidence | 3 | 3 | 2 green, 1 yellow (MLP) | None |

All five existing pose cache files remained byte-identical; no extra pose cache
was created. The initial cdbfc8 run starts from the video with automatic cache
lookup and re-runs the unchanged segmentation. Its 17 common rep rows match the
published run in every field except the generated run ID. The two reviewed
recordings use the frozen original boundaries and exact review anchors. Visual
v2 uses those same frozen inputs and the same selected comparison cases as v1.

The original 3-rep recording also exercises the existing ball-trajectory join.
Target evidence remains insufficient for a decisive target criterion. The other
videos have no supplied ball/target evidence in these runs. Therefore depth-green
does not imply full Valid: full validity remains Unverified except the explicitly
reviewed shallow rep in 259838, which is No Rep on depth evidence.

## AQA improvement and model comparison

The installed model is local `qwen3-vl:4b-instruct`, unchanged 4B quantized weights
with digest `84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.
Temperature is zero, seed 5810, context 16384, maximum response 900 tokens. No
model training, downloads, cloud calls, retries or unreported fallback occurred.

V1 supplied measured facts and timestamped sheets. Its raw responses confused
frame indices with seconds and sometimes called unequal timing identical.
V2 removes numerical measurements and source timing from the visual task. It
provides cell IDs, maps responses back to exact source frames, and leaves all
quantitative wording to code. It inspects visible ball/hand/body relationships.

Under the **same final mechanical screen**, 4/10 frozen v1 replies and
10/10 v2 replies pass the identity/citation/unauthorized-number checks.
This is a protocol reliability result, not a 100% correctness claim. The initial
v1 reports used an earlier screen; `protocol_comparison.csv` re-audits their frozen
responses with the final screen for this comparison. No model was retrained.

V2 selects six normal-return interpretations, two no-clear-issue interpretations
and two cannot-tell abstentions. It produces no new corrective technique cue in
these ten comparisons. That is preferable to fabricating an athlete fault, but
does not validate the model's ability to identify genuine coordination problems.

## Useful concrete evidence

- cdbfc8 Rep 16 versus Rep 1: pre-flexion time increases from 0.233 to 0.567 s
  (+0.333 s), while flexion-to-bottom changes from 0.533 to 0.500 s (-0.033 s).
  The paired images show the ball returning before descent. There is no basis
  for telling the athlete to rush the squat. This is more specific than a generic
  tempo warning. Receiving observations do not prove why a segmented duration changed.
- 259838 Rep 10 at 17.47 s: the owner supplied a shallow-depth label. The report
  gives a controlled-depth practice priority and a same-view next check. This
  is attributed human evidence, not a newly discovered model success.
- 35da856 wrong-person/boundary intervals receive no technique correction, no
  skeleton overlay and no red/yellow/green count. Original CSVs remain available
  for audit; their raw model labels are not silently rewritten.

## Visual audit and limitations

The source sheets, original frames and rendered scoreboard/detection-error video
were inspected. Local report media/replay paths exist. `evidence_audit.json`
records the nonexpert spot checks and remaining weaknesses. In particular, the
model's hidden prose still overstates visual similarity and sometimes says
"wait after catch" when its selected interpretation is normal return waiting.
Free prose is never shown as advice; selected patterns remain provisional.
Sparse images and fixed cue categories cannot establish timing, force, fatigue,
spinal alignment, ball contact, or expert technique. A normal receive pattern is
not a causal explanation for a shorter post-extension interval.

Independent expert labels: **0**. Quality precision/recall, advice usefulness and
training benefit are **not measured**. `coaching_review_blank.csv` supports paired
review of deterministic explanations and model interpretations on the same reps.
The most important next evaluation is whether qualified reviewers find the
suggestions supported and helpful, especially on real coordination-error cases.

## Tests and preservation

Final installed repository: **355 passed**, 14 existing Matplotlib/Pyparsing
deprecation warnings. New coaching tests: **22 passed**, including no silent model
fallback, cache/model provenance, exact review joins, detection-error abstention,
yellow semantics, numeric hallucination rejection, cell-to-frame mapping, and
withholding numerical measurements from the model payload. These are software
tests, not algorithm accuracy.

All preexisting Python source/test files were verified against pre-installation
SHA-256 hashes. Only new coaching modules/tests/docs and an appended README section
were installed. No shared schema, Wall Ball segmentation, source cache, historical
result, model weight, Git commit, push or merge was changed.

The overlay uses the available OpenCV encoder: silent MPEG-4 Part 2. The original
video remains embedded for replay; supply an installed FFmpeg path for H.264/audio.
Wall Ball is the implemented AQA adapter; other exercises keep their existing
shared pipeline and require their own phase definitions and coaching evidence.
