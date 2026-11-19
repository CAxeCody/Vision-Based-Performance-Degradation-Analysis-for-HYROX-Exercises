# Lunge assessment readiness — 2026-11-19

This snapshot demonstrates the new assessment path before real depth labels are
available. **No real lunge MLP is trained or enabled.** All depth predictions are
Unverified. No detection, AQA or fatigue accuracy improvement is claimed.

| Video | Baseline candidate reps | Usable depth contexts among candidates | Model enabled |
|---|---:|---:|---|
| sl1 | 2 | 2 | no |
| sl2 | 5 | 5 | no |
| sl3 | 1 | 1 | no |
| sl4 | 0 | 0 | no |
| test | 2 | 2 | no |

All five runs preserve baseline common CSV and lunge supplement contents after
excluding run_id; events also match. The new descriptor does not repair missed
repetitions. Among 18 manually annotated complete events, 12 have usable raw
depth contexts, including events missed by the baseline. All 21 manual records,
including three partials, remain in the new label template; depth labels are blank.

Local suite: **74 passed, 2 skipped** (the optional teammate-specific Wall Ball
cache is not present). New tests include numerical finite-difference gradients,
training-only scaling, linked-video/subject split isolation, checkpoint reload,
abstention, temporal side grouping and full-frame-count video rendering.
Synthetic model tests do not establish real-video classification accuracy.

Per-video folders retain assessment/temporal outputs and manifests. `readiness.csv`
and `verification.json` summarize checks. `local_demo.json` references the local
silent sl1 video (not redistributed here); `sl1_preview.png` shows one frame.
The baseline source recordings and raw pose caches remain in ignored local paths.

See `docs/LUNGE_DEPTH_MLP.md` for human labeling, preparation, training and
inference commands. Do not train on invented labels or treat unusable skeletons
as insufficient-depth examples.
