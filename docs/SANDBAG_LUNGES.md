# Sandbag Lunge baseline

Implemented 2026-10-29. Module: `src/hyrox/exercises/sandbag_lunge.py`.
This is a deterministic movement-segmentation baseline for walking-lunge clips.
It does not recognize a sandbag, verify knee-ground contact, identify an athlete,
classify competition validity, or measure physiological fatigue.

## Repetition and signal definition

One single-leg descent and return to extension is one repetition, not a left/right
pair. No forced alternation is applied. Shared `selected_side` remains the common
pipeline's fixed analysis side; it is not interpreted as the leading leg.

For each leg, use common raw pixel-space knee angles only when hip, knee and ankle
have finite in-image coordinates and visibility >= 0.5, in a detected frame.
Fill only internal gaps <= 0.15 seconds and smooth finite runs independently
with the common 0.33-second Savitzky-Golay helper. Preserve observed angles and
per-side interpolation flags in the supplement. This additional in-image gate
does not change raw caches or the common frame schema.

The segmentation signal is the maximum of the two smoothed knee angles; both
must be available. Thus both knees must show flexion near a detected bottom.
Detect minima with >= 20-degree prominence and >= 0.65-second separation.
Bracket a candidate by the nearest preceding and following >= 155-degree
extension observations within the same finite run. Require a bottom <= 140
degrees, >= 25-degree excursion on each side of the joint signal minimum, and
a 0.6–8-second interval. These are engineering thresholds, not HYROX rules.
Multiple deep minima sharing an extension bracket are excluded as ambiguous
rather than merging several lunges into one repetition.

`start_frame` is the last pre-bottom extension-threshold observation;
`extension_frame` is the first post-bottom extension-threshold observation;
`end_frame = extension_frame + 1`. This keeps the extension observation inside
the shared half-open interval `[start_frame,end_frame)`. Walking transitions
and standing pauses between cycles need not belong to a repetition. The start
is a knee-signal threshold, not a measured foot-strike or exact descent onset.
Clip-edge flexions and missing runs are retained in events/exclusions, never
promoted to complete repetitions. Undetected shallow/low-prominence motion is
not exhaustively enumerated by `exclusions`; zero exclusions does not mean full recall.

## Outputs

Common v1.0 CSV schemas and validity=`unverified` are unchanged. Additional tables
join on the four identity fields plus `frame_index` or `rep_id`:

- `sandbag_lunge_frames.csv`: independently gated raw and smoothed knee angles,
  interpolation flags, bilateral segmentation signal, bilateral torso lean.
- `sandbag_lunge_repetitions.csv`: start/bottom/extension/end, descent and ascent
  durations, per-side raw minimum/ROM/coverage and maximum torso lean, leading-leg
  proxy and evidence source, event-interpolation and feature-reliability labels.
- `events.json`: bottom candidates, accepted boundaries, exclusions and unavailable
  bilateral-signal intervals (all intervals half-open).
- `manifest.json`: thresholds, detector version, repetition definition and hashes.

Leading leg is only a 2D proxy: at the bottom, the side with a smaller observed
hip angle is labeled when both hip triplets are in-image/visible and the difference
is >= 15 degrees. Otherwise it is `unknown`. Front/rear hip projection may be
misleading, so the source is explicitly `hip_flexion_2d_proxy`. Torso lean is a
projected angle from image vertical (0–90 degrees), not anatomical trunk flexion.
Per-side raw ROM uses available observations; coverage must accompany it.
`OK` means bilateral knee coverage >= 0.7 without interpolated event support,
not validated event/angle accuracy or complete torso coverage. Missing torso
features remain empty. Event flags include interpolation within smoothing support.

## Run and evaluation

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/run_shared_pipeline.py --video data/sandbag_lunges/sl1.mp4 --exercise sandbag_lunge
.\.venv-hyrox\Scripts\python.exe -B src/run_shared_pipeline.py --pose-cache <cache.npz> --exercise sandbag_lunge
.\.venv-hyrox\Scripts\python.exe -B -m pytest
```

Local inputs are `sl1.mp4`, `sl2.mp4`, `sl3.mp4`, `sl4.mp4`, and `test.mp4` under
`data/sandbag_lunges`. They are development clips, not a held-out benchmark.
Contact sheets and run summaries in `outputs/lunge_review/` are local review aids.
No manual ground-truth annotations or accuracy claims are provided by this baseline.

Local execution on 2026-10-29 (all five CLI video runs succeeded):

| Video | Frames | Accepted complete candidates | Accepted bottom frames |
|---|---:|---:|---|
| `sl1.mp4` | 111 | 2 | 40, 82 |
| `sl2.mp4` | 292 | 5 | 23, 59, 94, 130, 259 |
| `sl3.mp4` | 315 | 1 | 130 |
| `sl4.mp4` | 397 | 0 | none |
| `test.mp4` | 189 | 2 | 29, 162 |

These are detector outputs, not true counts. In `sl1`, the initial flexed action
has no visible preceding extension and is excluded. In `sl2`, minima at 158 and
191 share an extension bracket and are excluded. Visual sampling confirms that
`sl3` and `sl4` contain additional lunges: the frontal-view baseline undercounts.
Video-input and explicit cache-input runs of `sl1` produced identical common and
supplement CSV contents after removing `run_id`, and identical events. The full
suite returned **53 passed, 2 skipped**; the skips require the unavailable
teammate-specific `wall_ball1.mp4` cache. Per-run manifests retain source hashes;
`outputs/lunge_review/baseline_summary.json` lists the reviewed output paths.

Side views produce clearer knee flexion than frontal views. Frontal projected
angles may remain near straight even during a real lunge; bilateral visibility
gating also deliberately excludes occluded motion. Camera motion, turning,
left/right landmark swaps, and multi-person tracking errors remain limitations.
No front-view fallback is silently substituted. Next iteration should annotate
all bottoms/boundaries, freeze this baseline, and evaluate a view-aware signal
with one-to-one temporal matching, count error, event precision/recall and coverage.

Tests cover complete/partial cycles, terminal recovery without a next descent,
missing runs, multiple minima, shallow motion, bilateral in-image gating, short-gap
flags, uncertain leading leg, alternating synthetic geometry, strict supplements,
and end-to-end export. Synthetic signals establish behavior, not real-video accuracy.

Implementation and documentation were authored with OpenAI Codex assistance;
review and real-video annotation remain necessary for scientific evaluation.
