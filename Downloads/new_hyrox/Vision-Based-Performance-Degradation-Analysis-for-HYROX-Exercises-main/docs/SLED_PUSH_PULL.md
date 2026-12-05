# Sled Push and Sled Pull baselines

Modules: `src/hyrox/exercises/sled_push.py`, `sled_pull.py`, shared engine `cyclic.py`.
Movement-segmentation baselines only: no sled, rope, load, lane/turn or athlete-identity
detection; every cycle stays `validity=unverified`. Thresholds are engineering choices,
not HYROX rules. Validated on synthetic geometry only (`tests/test_sled.py`); no real
sled video has been annotated yet.

## Why cycles instead of repetitions

Wall Ball and lunges have a discrete bottom. Sleds are continuous, so a "repetition" is one
cycle of an alternating-limb separation signal, measured peak to peak ([start,end) frames):

| Exercise | Signal (divided by video-median torso length) | One cycle = |
|---|---|---|
| `sled_push` | abs(left ankle x - right ankle x) | one step |
| `sled_pull` | abs(left wrist x - right wrist x) | one hand-over-hand exchange |

Dividing by torso length (shoulder-mid to hip-mid, pixels) makes the signal dimensionless
so camera distance does not matter. Short gaps (<= 0.15 s) are interpolated and smoothed with
the shared helpers; longer gaps split cycles and are listed in `events.json`
(`unavailable_intervals`). Peaks need >= 0.15 (push) / 0.2 (pull) torso lengths of
prominence. Peak-to-peak gaps outside 0.25-3 s (push) / 0.3-4 s (pull) are excluded with a reason.

## Outputs (common v1.0 CSVs unchanged, plus supplements)

`sled_<x>_frames.csv`: raw/smoothed normalized separation, interpolation flag, torso lean
(projected angle from image vertical, 0-90), hip-mid x, and in-image-gated knee/hip/elbow angles.

`sled_<x>_repetitions.csv` (one row per cycle): duration, rate per minute, peak/trough/amplitude
of separation, torso lean mean/max, `travel_direction` (left_to_right, right_to_left,
stationary, unknown), hip travel and speed in torso lengths, reliability label, plus:

- push: per-side knee min/ROM, elbow mean (arm lock-out proxy), `lead_leg` (2D ankle proxy)
- pull: per-side elbow min/ROM, hip min (hinge), knee mean, `larger_elbow_rom_side` (descriptive)

## Run

```powershell
python -B src/run_shared_pipeline.py --video data/sled_push/sp1.mp4 --exercise sled_push
python -B src/run_shared_pipeline.py --pose-cache <cache.npz> --exercise sled_pull
```

## Known limitations

- Side or three-quarter view works best; frontal view collapses horizontal separation.
- The sled can hide lower legs (push); rope and hands are small (pull). Occluded frames become
  gaps, never guesses.
- MediaPipe left/right labels can swap in side view, so side-specific columns and
  `lead_leg` are unreliable until checked against video.
- Camera panning or a moving athlete changes image-space hip travel; direction changes at turns
  are handled per cycle, but a turn itself is not detected.
- `separation_amplitude_torso` (peak minus trough) is biased low at high cadence; compare cycles with
  `peak_separation_torso` (see SLED_ITERATIONS.md, SL1).
- Trend reports exist (`src/run_degradation.py`); next step is annotating real clips and evaluating (SL1-SL3 are synthetic only).
