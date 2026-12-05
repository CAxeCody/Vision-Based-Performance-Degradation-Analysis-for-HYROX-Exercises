# Wall Ball AQA example

This example follows 17 candidate repetitions from the published [annotated replay and source tables](../latest_wall_ball/example/). The view review applies to that specific recording and run. It records source suitability; the project has no independent expert quality rating for this example.

| File | What to inspect |
| --- | --- |
| [metrics.csv](metrics.csv) | Twelve per-rep measurements, including the pre-flexion and flexion-to-bottom intervals. |
| [findings.csv](findings.csv) | The comparison for each rep and metric, including references, tolerance, status, coverage and evidence frames. |
| [view_review.json](view_review.json) | Run identity, source hash and attributed view review used for the numerical replay. |
| [Quality and pace figure](02_quality_and_speed.png) | Projected depth, knee–hip coordination and on-screen rep cadence from the saved notebook run. |
| [Coaching output](03_coaching.txt) | The original replay suggestions from that notebook run, which also used the saved frame review. |

The numerical replay gives 204 rep–metric rows. Eleven are flagged for review and 23 have insufficient evidence. Those are counts of individual measurements, so several can refer to the same rep. The [run command](../../docs/AQA_HANDOFF.md) reproduces both CSVs. The figure and text come from the fuller video review.

For reps 1 and 16, the time before sustained knee bend changed from 0.23 s to 0.57 s, while the bend-to-bottom interval changed by only 0.03 s. The feedback points to the transition into the squat. On-screen pace and depth are measurements from this view.
