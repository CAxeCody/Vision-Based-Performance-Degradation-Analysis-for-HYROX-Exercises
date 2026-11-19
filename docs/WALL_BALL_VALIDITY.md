# Phase 4A: Wall Ball validity evidence framework

This optional tool separates candidate repetition detection, image-space
measurements and verified rule judgments. It is not an automatic competition
judge. Direct/Residual TCN are not loaded. Production retains its existing
bounded linear signal interpolation; no unlimited coordinate imputation is
introduced. Validity evidence uses raw observed landmarks only.

## Run

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_validity.py --video data/wall_ball1.mp4
```

The CLI reuses a matching MediaPipe cache, calls the unchanged shared analysis,
and creates a unique directory under `outputs/wall_ball_validity/`. On a cache
miss it uses the existing shared pose estimator. Original shared CSVs and
schemas are unchanged. Additional outputs:

- `validity.csv`: one row per existing rep ID, statuses, overall decision,
  reason, reliability, evidence frame/time, depth and extension proxies.
- `validity_checks.csv`: one row per check per rep with its own evidence frame,
  timestamp, source and reviewer. Missing evidence frames remain blank.
- `validity_pose_evidence.csv`: per-frame/per-side raw pixel-derived features,
  original shoulder/elbow/wrist/hip/knee/ankle visibility and depth availability.
- `validity_manifest.json`: thresholds, rule scope, reviews and cache/code hashes.
- `rep_<id>_evidence.png`: bottom/extension images and within-rep curves.

Run/video identity and `[start_frame,end_frame)` are retained. The primary
evidence frame in the summary is the existing segmentation bottom; check-specific
frames are in the checks table. Confidence is deliberately blank: landmark
visibility and observation coverage are not calibrated rule probabilities.

## What the current measurements mean

Depth uses `(hip_y - knee_y) / shoulder_to_hip_length` in pixels, with image y
increasing downward. Positive means the detected hip center projects below the
knee center. For each side, report the median in bottom +/-0.15 seconds, clipped
to its rep. Require visibility >=0.7, in-image points, nondegenerate torso and
80% window coverage. Values above +0.05 or below -0.05 produce descriptive proxy
labels; the middle band and left/right disagreement remain ambiguous. These are
documented heuristic display filters, not calibrated competition thresholds.
Both sides remain separately available; no low-visibility side is filled in.

Neither a positive nor a negative 2D proxy automatically passes/fails depth.
Camera roll, elevation, perspective, foreshortening, landmark-center versus
anatomical-reference differences, and the detected bottom's timing need review.
Failure to meet the proxy at one frame cannot establish failure throughout a rep.
`--view unknown|poor|reviewed_side` records a human view assessment; even a
reviewed side view alone does not certify the anatomical criterion.

Extension searches after the bottom, before the exclusive rep end, selecting
the observed side/frame maximizing `min(knee_angle, hip_angle)`. Shoulder, hip,
knee and ankle define those pixel-space angles. Elbow angle and wrist height
relative to shoulder are reported at that frame when available. This is an
extension candidate, not an estimated release/contact time or proof of a
two-handed throw. No fixed knee threshold defines depth or a valid repetition.
Missing observations produce blanks/NaN; unsupported frames are not imputed.

## Tri-state decisions and rule scope

Every required check is `Valid`, `No Rep`, or `Unverified`:

1. Squat depth.
2. Extension/throw execution (precise applicable standard requires review).
3. Correct target contact.
4. Rule context: applicable season/division, ball/target specifications, start,
   two-hand execution and any other applicable conditions not measured above.

Any verified failure yields `No Rep`, even if other checks are unknown. All
four must pass for `Valid`; otherwise the result is `Unverified`. The additional
rule-context gate prevents three local checks from certifying an entire rulebook.
Only explicitly attributed human evidence currently produces pass/fail. Pose or
ball-overlap proxies cannot do so. Automated verified detectors may be added
later with their own validated evidence contracts; none is claimed here.

Rule research: the indexed official [2025/26 singles rulebook](https://hyrox.com/wp-content/uploads/2025/06/25_26-Singles-Rulebook_en_R1.pdf)
describes below-parallel squatting and a two-handed throw to the correct target.
The official PDF and [current rulebook page](https://hyrox.com/rulebook/) returned
403 during this implementation, so the latest season's full wording was not
verified. No numeric extension angle, division height, ball weight or automatic
full-compliance rule is asserted from this partial source. A reviewer must
select the event's actual applicable rules before issuing a complete verdict.

Optional review JSON is a list, supplied with `--reviews path/to/reviews.json`.
For example, the following **format example is not an actual video judgment**:

```json
[{"rep_id": 1, "check": "target_contact", "evidence": {
  "status": "Unverified", "reason": "Contact cannot be resolved in this view",
  "frame": 78, "source": "human_review", "reviewer": "reviewer-name"
}}]
```

Pass/fail entries require a nonempty reviewer, reason and frame inside that rep.
Unknown rep/check names and duplicate entries are rejected. Human review is a
trusted annotation interface, not independently machine-verified truth. Review
the whole relevant phase before declaring absence/failure. For criteria with
off-video contextual evidence, describe the source explicitly in the reason and
anchor to an applicable frame inside the rep. Reviews never change segmentation.

## Future ball/target interface

`BallObservation`: source-frame index, timestamp seconds, track ID, pixel center,
radius, visibility and nullable tracking confidence. Missing coordinates are
`None`, never zero. A trajectory is an ordered sequence of these observations.
`TargetRegion`: target ID, pixel polygon, `[start,end)` validity interval and
whether division selection is verified. Update regions for camera movement.
`PossibleContact`: frame, ball/target IDs, image-overlap flag and trajectory-change
flag. Its evidence is always `Unverified`, including overlap plus direction change.

These records must share the original video's pixel dimensions and timebase,
with `timestamp = frame / fps`; a future importer must validate synchronization,
track continuity, target interval and source video before joining reps. Spatial
overlap does not resolve depth ordering, real contact or correct target selection.
The current CLI does not ingest tracks or infer contact.

Recommended next step: manually mark the correct target ROI and ball centers on
this short video, then build a lightweight tracking baseline with explicit missed
detections. Examine trajectories around target proximity and ball departure,
record ambiguous contacts, and annotate independent contact/no-contact evidence.
Only after assessing those labels should an object detector or contact classifier
be selected. A hidden or offscreen target must remain `Unverified`.

## Actual local validation

Run: `outputs/wall_ball_validity/2746e9f7bedd37f9/20261029T060620Z-daadffac/`.
213 frames, three unchanged candidates, zero certified Valid/No Rep decisions.

| Rep | Bottom frame / seconds | Left depth median / torso | Right depth coverage | Extension frame | Knee / hip / elbow degrees | Overall |
|---|---|---:|---:|---:|---|---|
| 1 | 55 / 2.045 | 0.0944 | 0% | 78 | 177.88 / 177.06 / 158.61 | Unverified |
| 2 | 110 / 4.090 | 0.1356 | 0% | 131 | 176.84 / 177.51 / 163.59 | Unverified |
| 3 | 164 / 6.098 | 0.0925 | 0% | 196 | 177.21 / 177.94 / 147.91 | Unverified |

Left depth-window coverage is 100% for all three; right depth evidence is
unavailable at the 0.7 visibility cutoff, not a measured zero depth. Each left
proxy is `HIP_CENTER_BELOW_KNEE_2D`. Extension comes from the left side. View is
unreviewed; no manual rule evidence or target-contact evidence was injected.
All four rule-check statuses therefore remain `Unverified` for every rep.

Tests cover all three aggregate outcomes, unknown checks, untrusted proxy
certification, review joins and exclusive bounds, missing/low-visibility joints,
off-image points, side disagreement, view limitations and overlap without proof.
No claim of classification accuracy is possible without independent rep labels.
The full suite passed: **160 tests**. All four production CSVs match the retained
reference after excluding `run_id`; protected segmentation, features, pipeline
and pose source hashes are unchanged. The CLI also verified the raw cache hash
before and after analysis. All three evidence figures were visually inspected.

New code is confined to `src/hyrox/exercises/wall_ball_validity.py` and
`src/run_wall_ball_validity.py`; tests are `tests/test_wall_ball_validity.py`.
Shared modules and exercise algorithms remain unchanged. Other exercise modules
need not import this optional Wall Ball framework. No TCN training, AQA,
performance degradation scoring, commit or push occurs.
