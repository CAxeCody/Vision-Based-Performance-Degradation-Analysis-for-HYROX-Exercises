# Phase 4B: ball tracking and contact evidence

An optional offline baseline now exports ball image candidates, missing
detections, per-rep trajectories and possible target-contact evidence. It does
not certify a collision or count valid repetitions. No model was downloaded or
trained; production segmentation, pose, geometry and shared schemas are unchanged.

## Actual video inspection

`data/wall_ball1.mp4` has 213 decoded frames, 1280x720 pixels, nominal 26.893939
FPS (about 7.92 seconds). An opening shot change invalidates a single fixed ROI
across the whole clip; this experiment annotates only frames `[5,213)`.
The first five frames are explicitly unavailable, not tracked through the cut.

The dark medicine ball is visually identifiable while held, rising, near the
upper plate and descending. Hand occlusion, changes in ball texture/specular
highlights, motion blur and the dark equipment background complicate matching.
The inspected flight peaks stay in the image; this is not proof of continuous
visibility in every frame. A missing detector output does not mean the ball left
the image. No out-of-frame event is inferred from detection failure.

A thin, almost edge-on plate is visible around x=588..610, y=48..168. Its full
front-facing valid contact surface and division suitability cannot be established
from this view. The saved rectangle covers the visible candidate plate only,
not an imagined frontal target. It is labeled `CANDIDATE_REGION`, with
`correct_target_verified=false`. Initial rectangles were selected through Codex
visual inspection, explicitly `assistant_visual_annotation`, not human ground
truth or automatic detector predictions. Independent human correction is needed.

## Method and limitations

An initial dark circular-contour attempt merged the ball with background/hands
and produced unreliable outlines. The retained baseline uses two grayscale
image templates: held ball at frame 55, airborne ball at frame 25. It applies
[OpenCV normalized template matching](https://docs.opencv.org/4.5.1/df/dfb/group__imgproc__object.html)
inside an explicitly annotated trajectory search rectangle. It is transparent,
lightweight and image-driven, but specific to this video and fixed apparent size.

Acceptance requires NCC >=0.60, an alternative-location margin >=0.04 and
displacement <=70 pixels from the last accepted center. Low-texture templates
are rejected. After three missing frames, full-ROI reacquisition is allowed.
Every gap begins a new track segment; identity after reacquisition is uncertain.
No predicted/extrapolated/interpolated positions are emitted. Direction uses
only consecutive accepted detections (image y down; +/-2 px stationary band).
`tracking_confidence` is the NCC score, **not a calibrated probability**.
`ball_visibility=DETECTED_CANDIDATE` means an accepted image match, not proven
ground truth. Missing rows are `UNKNOWN`, with blank center/box/confidence.

Templates were selected from this same video, including future frames. Results
are an exploratory offline demonstration, not held-out accuracy, an online
causal tracker or evidence of generalization. Search region, template scale and
score thresholds need revalidation for another camera/video. The current
implementation holds this short video in RAM; it is not intended for long files.

## Reproduction and annotation

Replay the saved, video-hash-bound annotation:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_tracking.py --video data/wall_ball1.mp4 --annotations outputs/phase4b_inspection/annotations.json
```

All inputs and outputs are local. A fresh run always creates a new directory.
Saved annotations are copied into each run, so its `annotations.json` can also
be passed to this command. Paths under `outputs/` are ignored by Git.

For human annotation on a desktop with OpenCV GUI support:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/annotate_wall_ball_tracking.py --video data/wall_ball1.mp4 --frame 55 --start-frame 5 --annotator your-name --output outputs/my_tracking_annotations.json
```

Select the actual ball box, full trajectory search region and visible target
region, pressing Enter for each. Use `--target-not-visible` if no target region
is observable: this saves `TARGET_NOT_VISIBLE` with a null box. Cancelling a
selection fails without saving. Output uses exclusive creation, not overwrite.
The GUI entry point was implemented but not interactively exercised by a human
in this run. JSON ingestion/identity/bounds validation was exercised.
Multiple explicit `{frame,bbox:[x,y,w,h]}` templates can be added to the JSON.
Coordinates are original pixels, not normalized or resized display coordinates.
The currently supported ROI is static for one annotated shot; moving-camera or
multi-shot inputs require separate annotations/runs, not invented coordinates.

## Contact evidence and integration

Candidate contact is ball-box distance <=15 px from the candidate target box.
This includes proximity as well as overlap. Adjacent evidence frames are grouped
without bridging missing detections. Vertical direction reversals are recorded,
but gravity causes such reversals even without impact. They are not labeled
confirmed rebound or collision.

Contact searching starts **after the existing squat bottom**, inside the same
`[start_frame,end_frame)` rep boundary. The boundary can contain the previous
throw's descent; searching the whole rep would misattribute that event. Ball rows
retain their literal rep interval assignment; only contact searching is restricted.
This does not modify segmentation or manufacture new release events.

Evidence categories:

- `Observed Contact Evidence`: only an explicitly attributed human observation
  through optional `--contact-reviews`; not produced automatically here.
- `Possible Contact`: accepted image detections near/overlapping the region.
- `No Visible Contact`: no proximity with complete accepted post-bottom coverage;
  still not proof of a miss, because detections/region may be wrong.
- `Unverified`: invisible target or insufficient tracking evidence.

An optional contact-review JSON list contains `rep_id`, `frame`, `status`,
`reviewer`, and `reason`. Frame must fall within that rep; duplicate reviews are
rejected. Original track events remain saved, and human reviews are preserved
separately. An observed-contact annotation does not by itself certify correct
target selection, squat depth, execution or the event's full rules. Therefore
Phase 4B passes all these contact categories to Phase 4A as **Unverified rule
evidence**, with detailed reasons; it never silently changes a rep to Valid.
`confirmed_contact=false` means no machine-certified contact, even if a human
observation is supplied. Formal rule reviews remain the separate Phase 4A path.

## Actual results

Final run:
`outputs/wall_ball_tracking/2746e9f7bedd37f9/20261029T064723Z-a698b93d/`.

| Rep | Accepted candidates / rep frames | Coverage | Possible-contact frames [start,end) | First / last evidence seconds | Contact / overall |
|---|---:|---:|---|---|---|
| 1 | 44 / 56 | 78.57% | [79,90) | 2.937 / 3.309 | Possible Contact / Unverified |
| 2 | 43 / 55 | 78.18% | [134,145) | 4.983 / 5.354 | Possible Contact / Unverified |
| 3 | 32 / 53 | 60.38% | [189,198) | 7.028 / 7.325 | Possible Contact / Unverified |

All three near-target windows contain image upward/downward reversal; this
cannot distinguish gravitational flight apex from physical target contact.
No human contact labels were injected. These coverage figures are **not detection
precision/recall or localization accuracy**; there are no independent ball boxes
or contact ground-truth labels yet. The third rep has more rejected matches,
especially around holding/rising frames; failures are not synthesized as visibility.

Main failure modes are appearance change/hand overlap, blur, fixed template
scale, and possible confusion with background objects. Visually inspected failure
frames include 44, 66, 102, 122, 157 and 171: a ball can still be present when
the template is rejected. Some accepted candidates may also be inaccurate;
independent frame labeling is needed to measure that, not just coverage.

Artifacts:

- `ball_trajectory.csv`: 213 rows, frame/time, rep ID, pixel center/box, score,
  visibility state, missing flag, direction, displacement, segment and reason.
- `contact_evidence.csv` and `possible_contact_events.csv`: rep summary and event
  windows. `last_evidence_s` refers to the last observed frame, whereas
  `end_frame` is exclusive.
- `validity.csv`, `validity_checks.csv`: Phase 4A results with contact reasons.
- `tracking.mp4`, `target_roi.png`, `rep_1/2/3_trajectory.png`,
  `tracking_failures.png`: reviewable overlays, curves and rejected detections.
- `annotations.json`, `human_contact_reviews.json`, `tracking_manifest.json`:
  provenance, thresholds and source/cache hashes.

The full automated suite passed: **169 tests**.
All four shared production CSVs match the retained reference except `run_id`.
The raw video and Pose Cache hashes were checked before and after the run.
Tests cover unavailable targets, missing/offscreen-like image evidence,
interrupted tracks, ambiguous duplicate detections, implausible jumps, constant
templates, video identity, half-open event assignment and preceding-throw leakage.

## Next step

First label independent ball boxes across held/rising/near-target/falling phases,
including accepted matches and rejected frames. Have a person verify the visible
plate ROI and annotate contact as confirmed/ambiguous with reasons. A clearer
camera angle or second view may be necessary to resolve contact; a better 2D
detector alone cannot resolve hidden contact geometry.

The current baseline is useful for reviewing flight timing but incomplete for
robust ball detection. There is no evidence yet that YOLO is necessary or would
solve these failures; no pretrained detector was evaluated. Compare one on the
independent labels if broader-video coverage is needed before considering any
training. Do not use training-video template coverage as a model benchmark.
Only combine verified contact evidence with independently verified squat,
execution and applicable-rule checks to establish Valid or No Rep.

New code: `src/hyrox/exercises/wall_ball_tracking.py`,
`src/run_wall_ball_tracking.py`, `src/annotate_wall_ball_tracking.py`, and
`tests/test_wall_ball_tracking.py`. No new dependencies, TCN integration, AQA,
performance scoring, commit or push.
