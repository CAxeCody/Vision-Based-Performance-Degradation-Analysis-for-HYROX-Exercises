# Sandbag lunge manual bottom annotations

`sandbag_lunge_bottoms.csv` contains the user's confirmed annotations, extracted
unchanged from `data/sandbag_lunges/manually_annotate.xlsx`, `Sheet1!A1:E22`.
The source workbook remains unchanged and local; its SHA-256 and extraction
details are recorded in `sandbag_lunge_bottoms.source.json`.

One row is one manually observed single-leg lunge, not a left/right pair.
`bottom_s` is decimal seconds from the clip start. `complete=yes` means the user
observed the full descent and recovery, not verified knee-ground contact or rule
validity. `complete=no` marks clip-edge partial cycles. Notes retain uncertainty
and occlusion information. There are 18 complete and 3 partial cycles across five
development clips. Annotation times are approximate, not independently validated
frame-accurate ground truth.

The 2026-10-30 baseline evaluation uses ±0.25 s one-to-one bottom-event matching,
with 0.10/0.15/0.40 s sensitivity checks. Only manual complete cycles are recall
targets. All accepted detector cycles remain predictions; predictions at partial
events would be false positives for this complete-cycle task. Partial annotations
are retained in the detail output. This evaluates bottom events only, not start/end
boundaries or movement validity. Do not change manual times to fit predictions.

From the repository root:

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/evaluate_lunge_baseline.py --annotations annotations/sandbag_lunge_bottoms.csv --run-index outputs/lunge_review/baseline_summary.json --output outputs/lunge_evaluation_new
```

The saved run index points to the existing local baseline run directories. Those
raw run artifacts/videos are ignored by Git and must be available to rerun the
evaluation. The curated CSV/JSON results in
`results/sandbag_lunge/baseline_evaluation_20261030/` are small and trackable.
