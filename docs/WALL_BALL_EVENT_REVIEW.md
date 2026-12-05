# Wall Ball observable-event review

This optional research tool compares fixed explanations, the existing sparse
vision interpretation, and sparse/dense single-frame state evidence on the same
repetitions. It does not change the default coaching pipeline, depth validity,
shared CSV schemas, pose caches or repetition boundaries.

Use it to investigate **what happened in the visible sequence** before deciding
whether a technique suggestion is justified. A visible hold may be intentional
rest. Yellow depth remains acceptable-borderline. No automatic quality, fatigue,
performance degradation or validity score is added.

## Run

Reuse an existing shared analysis if available. For a new video:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_shared_pipeline.py --exercise wall_ball --video "C:/Videos/example.mp4"
```

Create a small view review JSON bound to the exact video hash and printed run ID:

```json
{
  "video_sha256": "SHA256_OF_THE_ANALYZED_VIDEO",
  "run_id": "RUN_ID_FROM_MANIFEST",
  "view_reviewed": true,
  "reviewer": "Reviewer name and what was checked",
  "exclusions": [
    {"rep_id": 4, "reason": "Detection error: pose belongs to another person"}
  ]
}
```

Only set `view_reviewed` after inspecting the source and relevant repetitions.
Use one source-group ID for all crops/views/encodes of the same recording.
`prospective_evaluation` is a declared role, not proof that an upload is independent
of other recordings or of the pretrained model's training data.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_event_review.py prepare --analysis-dir "outputs/runs/VIDEO_ID/RUN_ID" --video "C:/Videos/example.mp4" --review-config "review.json" --source-group-id "original_recording_01" --split development --rep-ids 2 5 --reference-rep 1
```

Preparation writes a new timestamped folder and prints its path. Inspect
`annotate.html` before any model predictions. It contains original decoded frames
and blank fields, with no model judgments. Mark event intervals or `uncertain` /
`not_visible`, enter reviewer/provenance information and export the JSON. Do not
copy model timestamps into human labels. Retain separate files for independent
raters; adjudicate disagreements explicitly rather than silently averaging them.

With the existing local vision service running:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_event_review.py compare --prepared-dir "PREPARED_FOLDER" --model qwen3-vl:4b-instruct
```

The methods default to `v2_sparse events_sparse events_dense`; a deterministic
explanation is always saved alongside them. Use `--annotations "reviewed.json"`
to compute event-timing discrepancies against attributed, prediction-blind human
labels. Without these labels, timing-error fields remain null. All comparisons
are new timestamped outputs. The CLI does not automatically enforce a whole-study
test split: freeze code/model/cases and record source grouping before prospective
evaluation, as done in this pilot's `protocol_lock_v3.json`.

## What the four arms mean

| Arm | Input and output | Limit |
| --- | --- | --- |
| Deterministic | Existing pose-derived features for the fixed target/reference reps; factual differences only | Boundary/angle proxies cannot establish a catch or technique fault |
| `v2_sparse` | Current paired-sheet prompt and cue selector, reused without alteration | Sparse frames can miss a post-catch hold; mechanical acceptance is not correctness |
| `events_sparse` | Full-size original frames classified independently into ball/hand relation, posture and arm position; code groups transitions | Changes both visual task and presentation relative to v2; not a density-only comparison |
| `events_dense` | Same classifier/aggregation as event-sparse, denser samples inside the identical window | Event-sparse versus event-dense isolates density; more estimates do not prove lower error |

All visual methods use the same source time intervals. Dense sampling includes
every sparse frame. Windows extend 1.5 s before the frozen rep start and 0.15 s
after its end, clamped at video boundaries. Extra context does not change the
shared `[start_frame, end_frame)` boundaries. The existing bottom anchors the
reviewed cycle so a neighbouring squat is not chosen merely because it is longer.

No pose metrics, human event labels or timing values are given to the frame-state
model. Identical per-frame predictions can be reused via image/model/prompt/option
hashes; this cache contains no human truth or temporal context. Do not compare
cached wall-clock runtime as cold-inference speed.

## Events versus posture proxies

The human annotation targets are visible receipt, descent onset, bottom,
near-upright arrival, arm-motion onset and visible release. The frame-state model
does **not** resolve all these events:

- Separated ball to apparent hand overlap is not confirmed secure receipt.
- Upright to bent is a coarse crossing, generally later than descent onset.
- Front-of-body hands to above-head hands is not arm-motion onset.
- Bent to upright is not anatomical full extension.
- Apparent overlap to separation does not establish ball direction or target contact.
- Bottom is left unresolved by the categorical-state estimator.

Reports name these estimands explicitly. Any comparison with human onset labels
measures proxy discrepancy, including this systematic bias. Report interval gap,
midpoint error and bracket width together: broad overlapping brackets can have
zero interval gap while still being imprecise.

The system can report consecutive **sampled** upright/overlap observations when
the actual catch precedes the window. This is a replay candidate, not proof of a
continuous hold or an unnecessary pause. A 0.20 s reporting resolution is an
engineering setting, not a coaching standard. No model-generated free prose is
turned into new corrective advice by the event methods.

## Files and isolation

- `src/hyrox/aqa/event_media.py`: matched windows, dense/sparse sampling and source PTS.
- `event_model.py`: local single-image states, cached provenance and coarse crossings.
- `event_review.py`: interval checks, uncertainty, annotation and timing evaluation.
- `event_report.py`: prediction-blind annotation page and comparison report.
- `event_workflow.py`: prepare/compare orchestration over frozen shared exports.
- `src/run_wall_ball_event_review.py`: optional entry point.
- `tests/test_event_review.py`: event provenance, missing/censored cases, context,
  misleading proxy wording, neighbouring-cycle selection and cache/input isolation.

This is a Wall Ball adapter. Teammates continue to use the unchanged common pose,
geometry, signals, exports and exercise interfaces; they need their own event
definitions before reusing an AQA event-review workflow.

## Current evaluation boundary

See `AQA_EVENT_VALIDATION_20261204.md` for measured pilot results. Public teaching
clips are development references, not independent quality ground truth. The first
prospective pilot uses one reserved recording and six preselected comparisons.
Independent human event/quality labels are still required to estimate timing
accuracy, advice precision/recall and usefulness. A frame-state result passing
schema checks, or a larger number of event proposals, proves none of these.
