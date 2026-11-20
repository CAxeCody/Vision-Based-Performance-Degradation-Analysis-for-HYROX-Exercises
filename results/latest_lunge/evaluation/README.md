# Lunge baseline: manual event comparison

Primary matching tolerance: ±0.25 seconds. One-to-one bottom-event matching.
Manual complete cycles only; partial clips remain in the event comparison. No detector changes.

| Video | Manual complete | Predicted | Matched | Missed | False positive |
|---|---:|---:|---:|---:|---:|
| sl1.mp4 | 2 | 2 | 2 | 0 | 0 |
| sl2.mp4 | 8 | 5 | 5 | 3 | 0 |
| sl3.mp4 | 3 | 1 | 1 | 2 | 0 |
| sl4.mp4 | 2 | 0 | 0 | 2 | 0 |
| test.mp4 | 3 | 2 | 2 | 1 | 0 |

Total: 10 matched, 8 missed, 0 false positives.
Precision 100.0%; recall 55.6%; F1 71.4%.
Matched-event MAE 0.0667 s; maximum 0.1500 s.

These are bottom-event metrics on five development clips, not competition validity,
angle accuracy, segmentation-boundary accuracy, or held-out performance.
Zero observed false positives in this small sample does not establish general precision.
Diagnostic missingness is sampled at the nearest manual-time frame and is evidence,
not a proven physical cause. Manual times are approximate; do not interpret milliseconds as annotation precision.

See event_comparison.csv for all manual events, tolerance_sensitivity.csv for timing sensitivity,
and evaluation.json for input/source hashes.

Frozen inputs are retained here as manual_annotations.csv (21 original events),
annotation_source.json and run_index.json. Paths in evaluation.json describe the
original execution; use these colocated snapshots to reproduce after cleanup:

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/evaluate_lunge_baseline.py --annotations results/latest_lunge/evaluation/manual_annotations.csv --run-index results/latest_lunge/evaluation/run_index.json --output outputs/lunge_evaluation_new
```
