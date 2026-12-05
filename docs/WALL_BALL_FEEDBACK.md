# Wall Ball temporal evidence and feedback pilot

This optional downstream experiment reads existing shared CSVs. It does not change
MediaPipe, pose caches, geometry, segmentation, depth MLP labels, validity evidence,
or the public Frame/Rep schemas. AQA quality scores and fatigue/degradation scores
are not implemented. Other exercise modules are unaffected.

## Scope and evidence

The first questions are descriptive: how does the rise-to-arm-motion transition
vary, and how do repetition duration and phase allocation vary within a video?
No coordination ground truth, ideal millisecond threshold or expert labels are
invented. Earlier reps are a within-video reference, not a gold-standard demonstration.

Input files in an existing analysis directory:

- `manifest.json`: video/run identity, FPS and source provenance.
- `frames.csv`: raw bilateral pixel-derived knee/hip angles and interpolation flags.
- `repetitions.csv`: frozen `[start_frame,end_frame)` intervals.
- `wall_ball_frames.csv`: bilateral wrist-relative-height and visibility.
- `wall_ball_repetitions.csv`: bottom/extension proxy frames and event reliability.

No old MLP/TCN weights, raw pose cache or legacy CSV is required. The loader validates
common and Wall Ball schemas, identities, side consistency, frame/time synchronization,
rep-to-supplement joins and phase lengths. Source hashes are checked again after export.

The wrist feature is `(shoulder_y - wrist_y) / pixel_torso_length`. Its derivative
is relative-height speed, **not elbow extension, muscle activation, actual force,
ball release or catch**. Normalizing by the projected torso does not remove camera
bias and can itself affect the signal. The existing selected body side is retained;
we do not switch sides to obtain a preferred answer.

## Frozen initial measurement recipe

1. Keep only observed, finite source measurements whose required joint visibilities
   are at least 0.7. Knee uses hip/knee/ankle; hip uses shoulder/hip/knee; wrist uses
   shoulder/hip/wrist. There is no new interpolation.
2. Smooth each finite run inside each frozen rep using the shared Savitzky-Golay
   utility, initially 0.17 seconds. At 30 FPS its effective window is five frames.
3. Differentiate only within those finite runs. Remove filter/gradient edge support.
   Neither a missing gap nor a neighboring/excluded rep supplies derivative context.
4. Search from the existing bottom through 0.30 seconds after the existing extension
   proxy, bounded by the exclusive rep end. Require 80% raw and derivative coverage.
5. Identify a single positive speed-peak band above 90% of the maximum. Withhold
   broad bands (>0.20 s), multiple bands, edge peaks and peaks next to missing support.
   Minimum observed ranges are five degrees / 0.10 projected torso lengths, solely
   to avoid calling almost-flat signals identifiable motion events.
6. Report `wrist_peak_time - knee_or_hip_peak_time`, alongside individual event
   frames, coverage, band extent and abstention reason. No sign or magnitude is
   classified as good/bad. `1/fps` is timestamp quantization, not total uncertainty.

These are detector settings, not learned or expert-validated coaching thresholds.
The 0.17-second configuration was set before reading the real results. The pilot
also records 0.23/0.33-second sensitivity (7/11 frames at 30 FPS); it does not pick
the setting that produces the most favorable interpretation.

An unreviewed view, explicitly excluded identity failure, incomplete cycle,
interpolation around source events or low knee coverage prevents timing comparison.
Visibility is not a person-identity guarantee: wrong-person poses can be confident.
For the previously reviewed 35da856 clip, frozen Rep IDs 6, 7, 9 and 11 are excluded.
They remain in the report with reasons; source segmentation is not edited.

## Run

```powershell
python src/run_wall_ball_feedback.py --analysis-dir results/latest_wall_ball/example --view-reviewed
```

This runs entirely from the published latest CSV snapshot. It creates a fresh
`outputs/wall_ball_feedback/<video_id>/<run_id>/` directory. No model is called.
Only pass `--view-reviewed` after checking identity and view suitability.

To include visual evidence, add the matching original:

```powershell
python src/run_wall_ball_feedback.py --analysis-dir <frozen-run> --video <matching-original.mp4> --view-reviewed
```

Video SHA-256, FPS, dimensions and decoded frames must match. The exporter selects
first/middle/last eligible reps, with no selection based on model outputs, and saves
short native-rate silent MP4s plus timestamped 3x3 contact sheets. The local vision
adapter currently sends **contact sheets only**, not full videos. Both visual
conditions use the exact same image bytes. Sparse images cannot validate 33 ms peaks.

Exclusion JSON supplied with `--exclusions <file.json>` must contain the exact
`video_sha256`, `run_id`, and an `exclusions` list of `{rep_id, reason}` objects.
Unknown IDs and mismatched provenance fail rather than silently reassigning reviews.

Outputs:

- `report.html`: readable measured trends, per-rep reliability, template feedback,
  representative source images and velocity plots when media is provided.
- `evidence.json`, `temporal_features.csv`, `temporal_signals.csv`: independent
  diagnostic outputs; nulls remain unknown, not zero.
- `template_feedback.json`: deterministic descriptive baseline, not an LLM result.
- `template_comparison.json`: only the exact reps used in the model comparison.
- `requests/`: frozen evidence-only, image-only (`video_only`), and images-plus-evidence
  (`video_plus_evidence`) tasks with identical coaching sources and rep context.
- `factual_review_blank.csv`: optional factual checks, not fabricated expert labels.
- `feedback_manifest.json`: configuration, hashes and explicit not-run model status.

Actual local model runs are saved separately under `llm_runs/`; the frozen evidence
manifest intentionally remains a record of the earlier preparation step.

## Sources and what they support

The catalog in `hyrox/feedback/sources.py` contains brief paraphrases with source IDs,
URLs, source type, review date and limits. It is a small curated context, not an
unrestricted web search performed by the model.

- [CrossFit: The Wall-Ball Shot](https://www.crossfit.com/essentials/the-wall-ball)
  motivates examining lower-body drive and the transition to the throw. It does not
  establish a universal numeric lag threshold or HYROX pass/fail criterion.
- [CrossFit: Functionality and Wall Ball](https://www.crossfit.com/essentials/functionality-and-wall-ball)
  motivates examining the receiving-to-squat transition. That transition is not
  measured here without reliable ball events.
- [QEVD](https://arxiv.org/abs/2407.08101) studies video-based fitness feedback and
  its timing; it is a research reference, not Wall Ball ground truth.
- [BoT-Feedback](https://arxiv.org/abs/2610.06972), a 2026 preprint, motivates giving
  a multimodal model structured motion evidence. Its reported results do not
  validate this implementation.

## Evaluation boundaries

Synthetic tests establish known-lag recovery, missingness/abstention behavior,
frame joins and no source mutation. Real video measurements establish that the
software runs on actual exports; they do not establish coaching accuracy.

Compare the template, image-only and image-plus-evidence methods on the same reps.
Record actual model/version/digest, runtime version, image hashes, prompt hash,
temperature, seed, latency and raw responses. No automatic retry repairs a failed
response. No template is substituted for a failed model response.

The response auditor checks Rep IDs, half-open evidence-frame bounds, known source
IDs, abstention consistency and agreement with supplied numeric measurements.
It cannot determine whether natural-language advice is true. In image-only trials,
disagreement with a pose-derived peak is recorded but is not declared ground-truth
error. Duration is different: it is exactly defined by the supplied frame boundaries
and FPS, so a wrong duration is a mechanical error in every condition. Missing claims
are counted explicitly; saying nothing is not 100% accuracy.

Independent factual review can check identity, visibility, a clearly visible pause
and whether a stated event occurred. Expert review or a properly designed before/after
intervention study would still be needed to claim coaching benefit or improved
action quality. LLM agreement is not an independent expert label.

## Team interface

The common pipeline stays unchanged. Teammates can build separate downstream evidence
adapters for their chosen exercises, reuse their frozen common frame/rep IDs, and
reuse the local transport and audit pattern with their own metric allowlist and
coaching catalog. Wall Ball's phases and wrist/leg rules must not become universal
requirements. New exercise support is not claimed by this pilot.
