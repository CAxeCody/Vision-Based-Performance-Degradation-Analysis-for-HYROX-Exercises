# AQA review validation — 2026-12-02

## Scope and GitHub audit

The configured remote was fetched read-only. `origin/main` was
`add453f964a7ff54ddf33b491977b6f9119dd2a9`, with Wall Ball and Sandbag Lunge modules.
No Sled module or AQA implementation was present on the fetched branches. The desktop
working checkout remained at `6807cb76b9c81f59b27159dccaea73c94c29fe23`; its uncommitted
feedback/LLM work was preserved. No merge, checkout, commit or push was performed.

The new implementation adds `src/hyrox/aqa/`, `src/run_aqa.py`, `tests/test_aqa.py`,
and AQA documentation. README gained a usage link. A comparison copy containing remote
main plus the existing local feedback modules was used to check team compatibility.
No existing production Python source was changed; source hashes were checked before
and after installation. Each real run also verifies the five frozen input hashes.

## Actual data

These are three existing development videos, not a new independent test set. Their
depth labels are not treated as action-quality labels.

| Video prefix | Frozen candidate reps | Source-eligible for AQA | Reference IDs |
|---|---:|---:|---|
| cdbfc8 | 17 | 17 | 1, 2, 3 |
| 259838 | 13 | 13 | 1, 2, 3 |
| 35da856 | 21 | 15 | 1, 2, 3 before interruption; 13, 14, 15 after interruption |

There are 51 source candidates and 45 eligible intervals. Reference reps remain visible
but are not evaluated against themselves. The published source segmentation is unchanged.

### Source errors found during review

35da856 already excluded Reps 6, 7, 9 and 11 because of mixed-person poses. Additional
nonexpert source-image inspection found:

- Rep 8 starts at frame 446 (14.87 s). The target is already near a squat bottom in
  that image, while the exported start knee angle is 175.54 degrees. The interval
  then reaches a second target squat bottom near frame 505 (16.83 s). Its 3.20-second
  cycle cannot safely be interpreted as slow target-person movement.
- Rep 12 starts at frame 1028 (34.27 s), with a standing bystander centered in the
  image and the target partly outside it. By 35.20 s the camera has returned to the
  target exercising. This is not a continuous start-to-bottom movement measurement.

The AQA review config excludes these two temporal intervals and partitions the recording
before/after the interruption. This does not change depth labels: a usable bottom-frame
depth measurement does not imply that its surrounding interval is usable for timing.
These source observations are not expert movement-quality ground truth.

## Same-input ablation results

| Video | Duration-only flagged reps | Multi-feature flagged reps | Stable multi-feature flagged reps |
|---|---|---|---|
| cdbfc8 | None | 7, 8, 9, 15, 16, 17 | 7, 8, 9, 15, 16, 17 |
| 259838 | 13 | 6, 13 | 6, 13 |
| 35da856 | 18, 19 | 18, 19 | 18, 19 |

The stable method produces 11, 3 and 6 individual metric flags, respectively. Multiple
flags can concern the same rep and are grouped in the HTML. All flags here concern
temporal allocation. No reliable new trunk or coordination fault is established by these
comparisons. More flags do not demonstrate better precision/recall. Stability gating
increases missing/withheld evidence but does not change the flagged Rep sets in this sample.

### A more specific explanation of the latest video

For cdbfc8:

| Interval | Rep 1 | Rep 17 | Difference |
|---|---:|---:|---:|
| Start to bottom | 0.7667 s | 1.1000 s | +0.3333 s |
| Start to sustained 10% knee-flexion proxy | 0.2333 s | 0.5333 s | +0.3000 s |
| Flexion proxy to bottom | 0.5333 s | 0.5667 s | +0.0333 s |
| Bottom to existing extension proxy | 0.5000 s | 0.5000 s | 0.0000 s |

Rep 17's flexion proxy is frame 895 (29.833 s) under all three smoothing settings.
The source contact sheet shows an upright receiving/waiting interval before the squat.
The supported recommendation is to review that interval, rather than prescribe faster
descent or diagnose fatigue. The added 0.0333 s during flexion is one video frame; this
is not a precise estimate of a clinically or athletically meaningful slowdown.

For 259838 Rep 13, the duration difference from reference Rep 2 is -0.60 s, entirely
accounted for by a shorter post-extension interval. The final-cycle boundary deserves
review; this is not evidence of improved whole-movement speed.

## What still fails or remains unavailable

The hip-speed-peak feature lacks three stable reference measurements in all three videos.
It therefore cannot support a reference comparison. Wrist/knee timing comparisons are
available for eight non-reference reps in cdbfc8 and nine in 259838; 35da856 has insufficient
stable reference pairs in its view groups. Normalized knee/hip progress comparisons are
available for 14, 10 and 9 non-reference reps respectively, and do not flag deviations.

The conservative dimension-level status remains Unverified when any required coordination
component is unavailable. This is deliberately distinct from saying that coordination is
good. Temporal proxies need event-level validation or a different validated measurement
before an automatic coordination verdict is justified. Consistently poor technique may
also appear similar to the initial reference reps.

There are no independent AQA labels. `evaluation.json` reports
`awaiting_independent_labels`, with null precision/recall/F1. No expert score, fatigue
diagnosis, learning benefit or real quality improvement is claimed. No local LLM call
was made in this iteration; advice is a deterministic conditional review cue.

## Software verification

- Installed local checkout: **333 tests passed**, including 16 new AQA tests.
- Remote-main compatibility copy: full suite **363 passed, 4 skipped**, followed by
  the additional phase-accounting regression passing independently. The skips require
  local caches not included in the isolated copy.
- Tests cover known timing shifts, additive wait/descent decomposition, angle-offset
  invariance (not camera invariance), missing endpoints, fragmented data, ambiguous
  evidence, identity exclusions, group isolation, provenance, frozen inputs, evaluation
  abstention semantics, generic non-squat metrics and no network/model calls.
- Existing Matplotlib/Pyparsing deprecation warnings remain; they are unrelated to
  algorithm accuracy. Static charts were visually inspected and report links checked.

## Open and reproduce

Open `outputs/aqa_review_20261202/index.html`. `pilot.json` lists exact source folders,
versioned reports and review configs. Each report links its measurement definitions,
original-video intervals, method comparison and blank independent review sheet.
`aqa_manifest.json` records source/code hashes and review provenance. Use the commands
and data contract in [AQA_REVIEW.md](AQA_REVIEW.md).

Next evaluation should freeze the candidate definitions on these development clips,
collect independent visible-issue labels on additional recordings, and compare the
three methods on identical labeled intervals. Review both flags and non-flags. Keep
reference/development and test recordings separate. Expert review is needed for claims
about technique correction; an LLM cannot supply independent ground truth for itself.
