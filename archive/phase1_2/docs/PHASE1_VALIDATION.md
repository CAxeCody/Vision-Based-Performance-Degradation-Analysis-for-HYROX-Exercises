# Phase 1 validation

Validated using an isolated workspace `.venv-phase1` environment, Python 3.10.12,
and `requirements.txt`. The original machine-default Python was 3.13 and lacked
OpenCV/MediaPipe; no packages were installed into that environment.

## Checks

- 19 tests passed in the isolated pinned environment. Tests cover pixel geometry,
  degenerate/missing landmarks, visibility, bounded interpolation, no edge
  extrapolation, gap-aware smoothing, CSV schema rejection/round-trip behavior,
  exclusive file creation, half-open rep intervals, raw cache round trips, and
  skipping inference-module imports on a cache hit.
- `pip check`: no broken requirements.
- Real video: `data/wall_ball1.mp4`, 1280x720, reported FPS
  26.893939393939394, 213 decoded frames.
- Imported `results/rep_boundaries_v2.csv` read-only: 3 candidate intervals.
- Two successful CLI runs used the same pose cache and separate output folders
  under `outputs/phase1_validation/2746e9f7bedd37f9/`. The second run did not invoke
  MediaPipe inference. Both exported 213 frame rows and 3 repetition rows.
- Additional no-boundary smoke runs with both other exercise identifiers reused
  the same cache and exported valid common frame tables plus header-only rep
  tables under `outputs/phase1_schema_smoke/`. These use the Wall Ball clip solely
  to check interface compatibility; they are not Lunge/Burpee analysis results.
- SHA-256 comparison of all 26 pre-existing source/result files: zero changes.
  Local reference hashes are retained under `phase1_checks/reference_hashes.json`.

No newly detected repetition count is claimed: the supplied boundaries were
imported unchanged. Their `complete` flag defaults to 0 because the input CSV does
not explicitly supply that field; `validity` remains `unverified`.

## Angle correction on identical cached observations

The old calculation uses normalized x/y directly. The new calculation multiplies
x by 1280 and y by 720 before calculating the angle. Both use the same landmarks
and minimum visibility 0.5. Differences below therefore isolate the coordinate
correction, rather than a rerun of the model or signal processing.

| Joint | Paired frames | Mean signed delta (deg) | Mean absolute delta (deg) | Max absolute delta (deg) |
|---|---:|---:|---:|---:|
| Left knee | 204 | -12.9135 | 12.9135 | 30.4581 |
| Right knee | 26 | -17.6016 | 17.6016 | 27.5169 |
| Left hip | 205 | -11.3285 | 11.3285 | 26.2730 |
| Right hip | 26 | -14.7368 | 14.7368 | 23.5726 |

Delta is corrected minus legacy angle. Differences are substantial enough that
old segmentation thresholds should not be assumed transferable. The left side
was selected by observed knee coverage. Short-gap interpolation and smoothing are
separate processing changes; the paired comparison above uses raw observations.

The cache preserves model z and visibility as returned; derived angles remain
2D view-dependent measurements, not calibrated 3D joint angles. Cross-machine
MediaPipe inference can vary; each new run generates its own paired report.
