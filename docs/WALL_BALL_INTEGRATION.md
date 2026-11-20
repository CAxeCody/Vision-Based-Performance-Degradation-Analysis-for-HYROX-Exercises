# Integrated Wall Ball evidence

This optional entry point runs the existing shared analysis and then adds evidence.
It does not change segmentation, frame/rep schemas, geometry, raw pose, or other
exercise modules. AQA remains team work for a later stage. No TCN is enabled.

## Run

From the repository root, using the existing environment:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_assessment.py --video data/wall_ball1.mp4 --depth-checkpoint outputs/models/depth_semantic_v3/semantic_mlp_seed5810_final.pt --view-reviewed
```

`--view-reviewed` records that a reviewer has checked subject identity and whether
the camera view is usable. It does not correct camera bias or certify technique.
Omit it when unsure: automatic depth and height-return decisions remain Unverified;
explicit human evidence still works. New users can install `requirements-validity.txt`.
Torch is only imported when `--depth-checkpoint` is used; weights are local, ignored
outputs, not an automatic download. The default shared entry point is unchanged.

- Use `--pose-cache <file.npz>` for cache-only execution, optionally with `--video`
  for images/tracking. Source video SHA-256 must match the cache.
- Add `--evidence-reviews <review.json>` for attributed corrections.
- Add `--ball-run <existing-phase4b-run-directory>` to reuse tracked observations.
  Video and cache hashes are checked; old ball rep IDs are discarded and reassigned
  using the current `[start_frame,end_frame)` intervals.
- Or add `--tracking-annotations <annotation.json> --video <video>` to run the
  existing OpenCV template tracker. Annotation format is unchanged from Phase 4B.
- Add `--evidence-images` with `--video` for sequentially decoded bottom images.
- Add `--overlay-video` with `--video` for a clear upper-right time/Rep/depth
  scoreboard. See [video output details](WALL_BALL_VIDEO_OVERLAY.md).
- Use `--analysis-dir <existing-shared-run>` to attach evidence to **frozen** reps,
  including runs with custom settings. This mode does not re-segment or copy shared
  CSVs; the assessment manifest references and hashes the original analysis files.
- Every invocation creates a new output directory. No historical output is edited.

## Separate outputs and meanings

`validity.csv` contains one row per accepted shared Rep, with video/run/rep identity,
half-open boundaries, model color, resolved color, source, model hash, class scores,
observation coverage, depth/target checks and overall states. `validity_checks.csv`
contains attributed per-condition evidence. `review_join_audit.csv` records matched
and unmatched corrections. Ball tables and the assessment manifest are independent
of `frames.csv`, `repetitions.csv`, and Wall Ball feature supplements.
Empty tables have a `.csv.empty.json` marker. Join on `(video_id,run_id,rep_id)`,
not row order; use `assessment_id` in the manifest to distinguish later reviews.

Depth meanings are shared between human labels and MLP outputs:

| Color | Meaning | Project depth condition |
|---|---|---|
| Green | Sufficient depth with margin | Pass |
| Yellow | Acceptable but borderline depth | Pass |
| Red | Insufficient depth | Fail |
| Unverified | Missing/unusable evidence | Unknown |

The optional 107-parameter classifier uses six observed hip-knee depth/torso
statistics over +/-0.20 seconds around the **existing** bottom frame. Side selection,
normalization and architecture match the selected checkpoint's training contract.
This entry point performs inference only; segmentation is unchanged. A small post-classification boundary adjustment
is documented below. Legacy binary checkpoints
whose yellow meant uncertainty are rejected. Original v1 used 117 samples
(104 green, 5 yellow, 8 red). V2 (historical local report) used 130 samples;
current [v3](DEPTH_MLP_V3.md) uses 147 samples (129 green, 9 yellow, 9 red).
Calibration and generalization remain limited.
Class scores are not calibrated confidence, and yellow is not an uncertainty flag.
Manual corrections preserve the model output separately and never retrain it.

### Small red/yellow boundary expansion (2026-11-18)

This adjustment was calibrated on v1. The user reviewed 259838 frame 366 (12.20s) and confirmed acceptable depth, allowing
yellow. The raw MLP scores are red 0.506516, yellow 0.482232, green 0.011252.
The default decision now changes raw red to yellow **only** when yellow is the
second-highest class and `red_score - yellow_score <= 0.03`. Green decisions,
clear red decisions, missing evidence, and manual-review precedence are unchanged.
This is a small user-calibrated decision boundary, not a knee-angle threshold,
not a retrained model, and not a general uncertainty-to-yellow conversion.

`--depth-red-yellow-margin 0` restores original argmax decisions. The selected
margin and calibration provenance are saved in the assessment manifest. The
independent validity CSV retains `depth_model_raw_color`, `depth_model_color`,
`depth_boundary_adjusted`, `depth_red_yellow_margin`, and unchanged class scores.
Final `depth_color` can still be overridden by an attributed human review.

On the same 13-rep clip, only 12.20s and 21.00s change from red to yellow; both
already have human yellow labels. The existing 127-row model dataset has no changed
predictions, including all eight human red samples (seven already predicted red,
one already predicted yellow). This is a calibration/regression check on known data,
**not independent evidence of better accuracy**. Historical artifacts remain intact.
Depth evidence images show depth PASS separately from overall Unverified when ball
evidence is unavailable. See the new versioned margin audit for exact outputs.

## Review contract

Example below is a format example, not an actual annotation:

```json
{
  "version": 1,
  "video_sha256": "FULL_SHA256_FROM_POSE_METADATA",
  "reviews": [{
    "evidence_id": "review-001",
    "check": "squat_depth",
    "bottom_frame": 366,
    "evidence_frame": 366,
    "label": "yellow",
    "reviewer": "reviewer name",
    "reason": "Reviewed the full descent; acceptable but borderline"
  }]
}
```

Use the exact `bottom_frame` from `wall_ball_repetitions.csv`, not a rounded time,
candidate ordinal, or rep number from a different run. Optional `run_id` locks the
document to one run; optional per-review `rep_id` is cross-checked. Evidence must
fall inside its rep. An excluded candidate stays `UNMATCHED_BOTTOM`; it is never
attached to a neighbor or inserted into segmentation. Duplicate corrections for
one rep/check are rejected; submit one resolved revision and keep earlier files.

Supported checks: `squat_depth`, `target_contact`, `extension`, `rule_context`.
Depth labels: green/yellow/red/Unverified. Extension/context labels:
Valid/No Rep/Unverified. Target labels: criterion_met, criterion_failed,
confirmed_contact, possible_contact, no_visible_contact, Unverified.
Decisive target labels require `correct_target_verified: true`; an absence claim
requires inspection of the full relevant phase. Do not infer failure from an
offscreen ball or missing tracking. Unlabeled reps remain model-only or Unverified.

## Two explicitly named validity scopes

Default `--policy project`: depth + the user's height/return target criterion.
Both must pass for project Valid; one demonstrated failure yields No Rep; missing
evidence gives Unverified. Forward lean is descriptive, not an automatic failure.

`--policy strict` preserves Phase 4A's four reviewed checks: depth, extension,
target contact and rule context. Both scopes are always exported. Neither the
project label nor a pose proxy claims official competition certification.

The optional automatic height/return proxy requires a reviewed visible correct
target (`target.status=VISIBLE_REGION`, `correct_target_verified=true`), a suitable
reviewed view, near-ROI/high observations, contiguous same-segment template matches
with scores >=0.60, and at least two upward and two downward displacements within
0.5 seconds each side. These are transparent integration heuristics, **not validated
contact-classification thresholds**. Existing candidate/unverified target ROIs are
not promoted. CSRT success flags are not correlation scores and cannot trigger this
proxy. `--ball-policy review_only` disables automatic target-condition passes.

Height-return can pass the project condition but never produce Confirmed Contact.
Gravity can also reverse a trajectory. Only an explicit attributed confirmed-contact
review sets that flag; strict overall validity still requires all four checks.
Template false positives remain a limitation. Human box evaluation is still needed.

## Reuse by teammates

No changes to `hyrox/pipeline.py`, `contracts.py`, `schemas.py`, or the exercise
registry are required. Teammates continue using `run_shared_pipeline.py` and their
own modules. The new Wall Ball evidence is a sidecar; later team AQA can join the
existing features and optional evidence by identity without changing common outputs.
