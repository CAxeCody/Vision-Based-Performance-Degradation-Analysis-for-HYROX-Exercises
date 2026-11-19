# Phase 3A validation: synthetic data only

## Selected run

`results/phase3a_baselines/20261028T211207Z-1fcf2c68/`

Command:

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_refinement_baselines.py --synthetic --output-root results/phase3a_baselines
```

Six synthetic actor IDs, two procedural curve variants each, 240 frames at 30 FPS.
The split uses three train, one validation and two test actors; no model is trained.
Four test sequences x four patterns x two sides x three lengths produce 96 masks
and 288 method-case rows. All identities and source metadata are marked synthetic.
This is a clean-annotation missingness experiment, not MediaPipe correction.

| Method | Gap frames | Hidden joint coverage | JPE (px) | Knee MAE (deg) | Hip MAE (deg) |
|---|---:|---:|---:|---:|---:|
| Raw | 5 / 10 / 20 | 0% | N/A | N/A | N/A |
| Linear | 5 | 100% | 0.5375 | 0.2979 | 0.2080 |
| Linear | 10 | 100% | 1.8481 | 1.0976 | 0.6948 |
| Linear | 20 | 100% | 7.3965 | 4.4494 | 2.7090 |
| Shared bounded | 5 / 10 / 20 | 0% | N/A | N/A | N/A |

Errors are conditional on recovered samples, not penalized/imputed zeros.
Knee/Hip values pool eligible left/right angle errors by recovered-frame count.
Raw has no hidden-point predictions. Shared bounded interpolation permits
floor(.15*30)=4 frames, deliberately retaining all longer gaps. This is expected
behavior, not evidence that a trained model is superior. A three-frame bounded
fill is separately covered by unit tests.

The run saves per-pattern/side breakdowns, original visibility, source/imposed
masks, derived-coordinate provenance, fixed test plans and code/data hashes.
`event_evaluation.json` explicitly says not_evaluated because no independent
Squat Bottom/Rep Boundary labels were supplied.

## Automated verification

**97 tests passed**, comprising the 43 existing production tests and 54 new
refinement/data tests. No tests were skipped on this machine.

New checks include:

- Exact joint order and shape, timestamps, source types and synthetic labels.
- Joint-name adapters, camera translation/projection, optional zero distortion,
  points behind the camera, invalid camera matrices, Penn-like label arrays,
  and read-only MediaPipe extraction. These are constructed adapter inputs,
  not a downloaded Fit3D/Penn release.
- Both sides, four patterns, 5/10/20-frame gaps, explicit/saved mask plans,
  deterministic seeds, start/end gaps, full-length gaps and missing endpoints.
- No edge extrapolation; linear recovery across long internal gaps; shared
  bounded behavior; exact recovery of constant-velocity synthetic trajectories.
- Source arrays/visibility are preserved; hidden values cannot affect baseline
  predictions or TCN-ready inputs; no full-trajectory smoothing is performed.
- Subject/original-recording leakage checks, manifest IO, duplicate protection,
  separate model confidence, conditional metric counts and missing-reference cases.
- Model predictions are rejected as ground truth; missing predictions/reference
  points do not create zero-valued error scores or fabricated event metrics.

A saved-plan replay also produced byte-identical metrics with a different
requested random seed: fixed positions take precedence. Earlier synthetic runs
are retained rather than overwritten.

## Production regression

Executed the unchanged production CLI on `data/wall_ball1.mp4`, reusing its cache.
It still produces 213 frames and three candidate cycles. Bottoms remain at
55/110/164; intervals remain [34,90), [90,145), [145,198).

Compared against the retained production result
`results/wall_ball/2746e9f7bedd37f9/20261028T070734Z-fe92811e/`:

- `frames.csv`, `repetitions.csv`, `wall_ball_frames.csv`, and
  `wall_ball_repetitions.csv` are identical after excluding run_id.
- Events and reliability JSON values are identical.
- Production `features.py`, `pipeline.py`, `pose.py`, and
  `exercises/wall_ball.py` remain byte-identical to their pre-Phase-3A hashes.
- The raw pose cache hash still matches the retained production manifest.

No production refinement flag was enabled, and raw v1 schemas are unchanged.
No existing results, raw video, cached pose, or archived experiment was overwritten.
No Git commit or push was performed.

## What remains unvalidated

- Dataset-release-specific file parsing, camera calibration and anatomical joint
  correspondence on actual Fit3D/Penn Action samples.
- Accuracy under natural RGB occlusion, low-visibility MediaPipe errors, real
  camera/viewpoint changes, or out-of-domain exercise motions.
- Any learned-model advantage: no TCN or other learned refiner exists yet.
- Downstream detection improvements: independent event truth and a defined scorer
  are still required.
- Production use of imputed landmarks: the new separate `RefinedPose` contract
  permits predictions, but the existing production transform still protects its
  raw masks/visibility. An opt-in, provenance-aware bridge is future work.

See [data and baseline guide](PHASE3A_DATA_AND_BASELINES.md) for real-data ingestion,
the Phase 3B input/output contract, and the minimal production-integration plan.
