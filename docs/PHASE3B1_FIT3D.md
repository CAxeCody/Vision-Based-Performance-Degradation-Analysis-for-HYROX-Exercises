# Phase 3B-1: local Fit3D preparation and validation

## Current status (2026-10-28)

**No real Fit3D data was found. Real-data integration is not yet validated.**
The workspace has `data/wall_ball1.mp4`, which has no independent joint labels.
`data/fit3d` does not exist. Filename searches of accessible portions of Desktop,
Downloads, `D:/26Fall`, `D:/trifo`, and `D:/BaiduNetdiskDownload` found no Fit3D or
`joints3d` files. This is not a claim that every disk/archive was inspected.

| Actual available Fit3D item | Count/status |
|---|---|
| Subjects / original recordings / camera sequences | 0 / 0 / 0 |
| Independently supervised frames | 0 |
| Verified anatomical mapping / RGB synchronization | Pending real data |
| Real JPE, Knee/Hip MAE, recovery coverage | Not evaluated |
| Real RGB overlays / bottom-region errors | Not available |
| Model training | Not performed |

Do not substitute the Phase 3A synthetic results or the generated video fixtures
in the automated tests for any of these results.

## Official sources and manual acquisition

- [Official download page](https://fit3d.imar.ro/download): requires an authorized
  login; lists Training Set (18 GB), Testing Set (1.4 GB), Submission Template
  (22 MB), and Dataset Info (12 KB). No public selective-download facility was
  confirmed. An extraction subset is not necessarily a smaller download.
- [Dataset description](https://fit3d.imar.ro/fit3d): describes eight training
  subjects, three test subjects, four cameras, 900 x 900 RGB at 50 FPS, and 47
  exercises. These are release descriptions, not verified local inventory.
- [Official tools](https://github.com/sminchisescu-research/imar_vision_datasets_tools):
  test Ground Truth is not released. Use a subject-held-out partition of labeled
  **train/** for this experiment; do not use official test as locally supervised data.
- [Dataset license](https://fit3d.imar.ro/legal): noncommercial research/education,
  personal single-user/nontransferable permission and redistribution restrictions.
  Keep authorized data and derived coordinate arrays local; do not upload them
  to the shared GitHub repository. The tools' software license is separate.

Manually obtain **Dataset Info** and authorized **Training Set** access. Keep only
the following matching files for selected original recordings initially:

```text
data/fit3d/
  info.json
  train/<real_subject>/
    joints3d_25/<exact_recording_name>.json
    camera_parameters/<real_camera>/<exact_recording_name>.json
    videos/<real_camera>/<exact_recording_name>.mp4
    rep_ann.json
```

The paths follow the official reader. `rep_ann.json` is useful provenance for
later repetition checks but is not interpreted as manually labeled squat bottoms.
It is not required by this initial coordinate importer. `info.json` must be read
to confirm release identities/action descriptions. GHUM/GPP, SMPL-X assets,
meshes, submission templates and official test videos are unnecessary for this
2D recovery experiment. Do not assume the portal can download each file separately;
if it only provides the full archive, download requires your explicit decision.

Start with one complete squat recording/view to inspect calibration. Then use
three distinct subjects (one per split) for an integration smoke test, with one
or two recordings and one view each. This is not enough to establish learning
generalization. Obtain six to eight subjects for the main study, aiming for
30–60 original lower-body recordings and one or two views per recording. Exact
exercise names, availability, frame counts and storage remain unknown until
the real inventory runs. Add squat-like/lunge movements only after inspecting
the official action definitions; do not select by substring alone.

## Local tools and workflow

The new tools are isolated under `hyrox.refinement`; they never run MediaPipe,
download files, train models, or change production schemas.

```powershell
# 1. Inventory actual subject/exercise/camera triples (no video decoding).
.\.venv-phase1\Scripts\python.exe -B src/prepare_fit3d.py --root data/fit3d

# 2. Explicit selection, first with reviewed=false. New versioned output each run.
.\.venv-phase1\Scripts\python.exe -B src/prepare_fit3d.py --root data/fit3d --selection data/fit3d_selection.json

# 3. Inspect output audit.json and overlays_*/frame_*.png. Correct selection/mapping,
#    review the real release, set reviewed=true, then rerun step 2.

# 4. Use the NEW reviewed run's manifest with the existing Phase 3A baseline CLI.
.\.venv-phase1\Scripts\python.exe -B src/run_refinement_baselines.py --manifest outputs/fit3d_preparation/<reviewed_run>/dataset_manifest.json
```

Local `fit3d_selection.json` structure (replace every identity with actual native
names; choose all camera views of each subject in the SAME split):

```json
{
  "schema_version": "fit3d_selection.v1",
  "mapping_reference": "REPLACE: release documentation + reviewed overlay frame IDs",
  "reviewed": false,
  "target_fps": 25,
  "window_length": 63,
  "window_stride": 16,
  "joint_indices": {
    "left_shoulder": 11, "left_hip": 4, "left_knee": 5, "left_ankle": 6,
    "right_shoulder": 14, "right_hip": 1, "right_knee": 2, "right_ankle": 3
  },
  "recordings": [
    {"subject": "REPLACE_SUBJECT", "exercise": "REPLACE_EXACT_RECORDING_NAME",
     "camera": "REPLACE_CAMERA", "split": "train",
     "annotation_fps": 50, "annotation_frame_offset": 0}
  ]
}
```

**The displayed indices are a provisional H36M-style mapping, not a verified
Fit3D/MediaPipe equivalence.** The official visualization establishes skeletal
connectivity; actual left/right identity and joint-center semantics must be
checked against release documentation and RGB before accepting this mapping.
There is no default mapping in code. A reviewed experiment must include train,
val and test. `reviewed=true` records your assertion of manual review, not an
automatic proof. A review run can contain a single recording.

Outputs: eight-joint `pose_*.npz`, `selection.json`, `audit.json`, random seeded
native-frame PNG overlays with named joints, `frames.json` linking prepared to
native RGB frames, and `temporal_windows.json`. Only reviewed runs publish
`dataset_manifest.json`. All files are exclusively created in a new directory.
Annotation, calibration and RGB SHA-256 values preserve provenance.

## Projection, labels and synchronization checks

`fit3d.project_native` follows the official reader/notebook convention: subtract
the native camera position T, then apply rotation R. It preserves the official
distorted-image projection algebra, including its p-component order, rather than
passing coefficients to OpenCV's different distortion model. The generic
Phase 3A OpenCV projection adapter remains unchanged.

Check on real data before accepting a manifest:

1. Original distorted RGB matches `intrinsics_w_distortion`; do not mix cropped,
   resized or undistorted images and native calibration. R is a proper rotation;
   world coordinates and T have matching units. Reject behind-camera points.
2. Check both static and fast-moving frames across multiple subjects/views.
   Inspect left/right, shoulder/hip centers, knee and ankle alignment. Fit3D
   MoCap-derived joint centers and MediaPipe landmarks are different definitions;
   report their systematic offsets separately from recovery error.
3. Native labels must be `[T,25,3]`. FPS is checked against RGB metadata and the
   video is decoded to verify coverage. An explicit frame offset maps annotation
   frame i to RGB frame i+offset. Trailing RGB frames are reported. Equal frame
   counts/FPS do not prove temporal alignment; inspect motion transitions.
4. Projection validity, in-image fraction and image visibility are distinct.
   Visibility remains **NaN** because the native camera projection is not an
   occlusion detector. Finite projected labels may exist for occluded joints.
   Out-of-image annotations are retained and reported, not clamped.
5. Default 50 -> 25 FPS uses exact frame decimation, no smoothing/interpolation
   before artificial masking. Nonintegral ratios (including 50 -> 30) fail
   explicitly. Use a separate synchronized resampling design if 30 Hz is needed.

Current importer requires constant-rate, frame-index-aligned source annotation
and video. Irregular timestamps/other release layouts need an explicit adapter,
not silent reshaping or inferred offsets. Native `rep_ann.json` is not yet parsed.

## Split and temporal-window protocol

Choose subjects before selecting windows, views, masking or augmentation.
If all eight official training subjects have useful labels, use five train,
one validation, two internal-test subjects. If six are available, use 4/1/1 and
acknowledge the weaker test sample. Final subject IDs and counts are pending.
No subject, original recording or video may cross splits. The checks reuse
`validate_splits`; source and target identities/timebases must match and duplicate
sequence pairs are rejected. Recording IDs include subject and exact native
recording name; camera ID is separate, so multiview leakage is detected.

Temporal windows are `[start_frame,end_frame)` indices into one sequence only;
63 frames, stride 16 is the initial setting. No boundary padding or cross-video
windows. Clean windows are an index, not pre-masked training tensors. In Phase 3B
apply training corruption before `window_tensors(masked_source,target,start,stop)`.
The model input function never receives the target. Tensor-zero placeholders
always carry masks; stored coordinates retain NaNs. Validation/test corruption
must be fixed per full recording before windowing, and overlapping predictions
must be reconciled before scoring each hidden point once.

## Real baseline protocol (not run)

Reuse `run_refinement_baselines.py`: ground-truth projection completion (source
equals independently labeled target), then mask knees, hips, ankles or all three
ipsilateral leg joints, both sides, for 5/10/20 consecutive frames. At 25 Hz these
are 0.2/0.4/0.8 seconds. This evaluates clean-label gap completion, **not** correction
of actual MediaPipe noise or proof of transfer to Wall Ball.

Raw leaves missing points, full linear fills internal gaps with both valid ends,
bounded uses the existing 0.15-second shared kernel (3 frames at 25 Hz, so does
not fill these 5/10/20 gaps). Do not tune this limit on test results. Report
conditional JPE in pixels and image-diagonal units, four individual knee/hip
MAEs, coverage and eligible counts by length/pattern/side. Compare only alongside
coverage; uncovered error is N/A, not zero. Fixed masks are exported/replayable.
The current default runner generates one gap per pattern/side/length/sequence;
for the actual study, preregister multiple nonoverlapping positions/seeds and
bootstrap summaries by subject/recording, not as independent overlapping windows.

For bottom-region analysis, supply manually reviewed bottom frames in prepared
coordinates or independently annotation-angle-derived minima, clearly labeled
as such. `preparation.bottom_region_metrics` restricts the existing recovery
metrics to a supplied +/-radius region. Use fixed mask plans centered on these
regions in addition to the random plans; score them separately. This helper is
available to an experiment driver; the default baseline CLI does not automatically
run a bottom-stratified study. It does not fabricate an event error or treat
Wall Ball detector events as truth. Without reference events it reports
`not_evaluated`. Later repetition/event scores require explicit definitions and
independent labels; Fit3D repetition intervals alone do not identify squat bottoms.

## Provisional Phase 3B training configuration (no model implemented)

Actual data scale is zero, so these are starting settings, not a finalized,
data-validated training configuration:

| Setting | Initial proposal |
|---|---|
| Target FPS | 25, exact decimation from native 50 |
| Window / train stride | 63 frames (~2.52 s) / 16 |
| Input | `[B,63,8,5]`, reshape to `[B,40,63]` for a 1D TCN |
| Channels | x, y, source visibility, usable-observation mask, visibility-known mask |
| Output | normalized xy `[B,63,8,2]`; no fake visibility/confidence |
| Normalization | image-center subtraction / max(width,height), aspect preserved |
| Small model | five k=3 conv layers, dilations 1/2/4/8/16, 64 channels (~63-frame receptive field); optional dropout 0.1 |
| Batch size | start 32, adjust to measured memory and available training windows |
| Split | fixed subject IDs; provisional 5/1/2 if all 8 labeled subjects usable |
| Loss | supervised valid-label mask, distinguish hidden vs observed losses |
| Validation | fixed val masks; tune exclusively on train/val |
| Test | locked subject split and identical masks for all methods; subject-aware uncertainty |

No learned normalization is fitted using test data. No GT hip-root centering is
allowed to leak a concealed hip into inputs. Off-image points and unknown image
visibility need explicit evaluation policy after reviewing the release.

Before training: verify the real inventory/overlays, freeze mapping/timebase/splits,
run random and bottom-region real baselines, inspect window counts per split,
then freeze configuration and masks. A second experiment must pair MediaPipe
predictions with independent annotations to assess domain transfer/joint-definition
bias before claiming improvement on Wall Ball.

## Compatibility and verification

Production Wall Ball segmentation/features, `pose_transform`, raw cache and
frame/rep schemas are unchanged. Refinement remains optional and disabled.
Other exercise modules retain their existing interface. The future learned
output uses the Phase 3A `RefinedPose` provenance/masks; it must not overwrite
MediaPipe visibility or caches. Filling source NaNs still requires the previously
documented optional bridge, not relaxing the production transform globally.

`tests/test_fit3d_preparation.py` adds constructed-camera, generated-RGB,
offset/FPS, review gating, split/window, no-target-leak and bottom-region tests.
**115 tests pass (97 existing + 18 new).** No real anatomical mapping or model
effect is certified by these fixtures. No new dependencies were needed.

Production regression used `data/wall_ball1.mp4` and reused the existing raw cache:
213 frames, three candidate repetitions. `frames.csv`, `repetitions.csv`,
`wall_ball_frames.csv` and `wall_ball_repetitions.csv` match the curated production
reference exactly after excluding `run_id`. The new run and machine-readable
readiness record are at
`outputs/phase3b1_production_check/2746e9f7bedd37f9/20261028T225255Z-ea125f14/`.
Core Wall Ball, feature, pipeline and pose-module SHA-256 values remain unchanged.
No existing experiment outputs were overwritten, and no commit or push was made.
