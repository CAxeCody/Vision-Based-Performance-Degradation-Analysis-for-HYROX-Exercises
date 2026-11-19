# Depth MLP v3 and regenerable-output cleanup (2026-11-18)

For a fresh checkout, use the [published latest snapshot](../results/latest_wall_ball/README.md)
and checkpoint `results/latest_wall_ball/model/semantic_mlp_seed5810_final.pt`.
The `outputs/` paths and historical data-assembly command below document the local
experiment; those older caches/models are intentionally not shipped on GitHub.

Local experiment checkpoint: `outputs/models/depth_semantic_v3/semantic_mlp_seed5810_final.pt`.
`outputs/models/current_depth_model.json` identifies the selected version. V1 and v2
remain available. Shared segmentation, schemas, pose caches and production code are
unchanged. The entry point still requires an explicit checkpoint to enable the MLP.

## Human labels and rejected pose samples

The user confirmed adequate depth in 35da856, but four samples contain mixed-person
pose errors and are excluded from both fitting and normalization:

| Original candidate Rep | Frame | Time | Reason |
|---|---:|---:|---|
| 6 | 381 | 12.70 s | Wrong/mixed-person skeleton; original MLP red |
| 7 | 436 | 14.53 s | Wrong/mixed-person skeleton; original MLP red |
| 9 | 556 | 18.53 s | Wrong/mixed-person skeleton despite original MLP green |
| 11 | 676 | 22.53 s | Wrong/mixed-person skeleton; original MLP red |

They are **not negative depth examples**. `excluded_samples.csv` retains their IDs
and reasons without putting their features in the training matrix. The other 17
accepted candidates are added as human-confirmed green samples. The prior 140 data
rows are preserved exactly. No pseudo-labels are used.

Dataset: 157 total = 147 train (129 green, 9 yellow, 9 red) + unchanged WB05 holdout
(10 green only). Source groups are disjoint across the train/holdout boundary; this
is not a cross-subject guarantee. This new clip is no longer an independent test.
The original frozen v2 predictions remain as a pre-label inference record.

## Fixed training recipe and results

The v2 script's network, loss and I/O helpers are reused: 107-parameter 6 -> 8 -> 4 -> 3
MLP, ReLU/dropout .1, training-only standardization, class-balanced CE, AdamW .005,
weight decay .001, 400 fixed epochs, seeds 5810/5811/5812. Seed 5810 remains the
preselected primary. No best-seed choice, test-based tuning, or added complexity.
The decoder margin stays .03.

Primary seed 5810, resolved predictions:

| Human class / subset | N | Red | Yellow | Green |
|---|---:|---:|---:|---:|
| Training red | 9 | 8 | 1 | 0 |
| Training yellow | 9 | 1 | 8 | 0 |
| Training green | 129 | 3 | 14 | 112 |
| New 17 training greens | 17 | 0 | 1 | 16 |
| Positive-only holdout | 10 | 0 | 0 | 10 |

Training balanced CE: 0.3282 / 0.3918 / 0.4749 across the three seeds. Smoke loss
decreased; checkpoint reload predictions were identical; excluded IDs are absent;
old model/data/source hashes were verified unchanged. The new-clip result is
training fit, not generalization. Added positive data does not guarantee improvement
on existing minority classes: e.g. one old red now predicts yellow. The small,
positive-only holdout cannot establish red/yellow accuracy.

Reproduce to an unused output directory (v2 recipe retained as a dependency):

```powershell
.\.venv-phase1\Scripts\python.exe -B outputs/models/depth_semantic_v3/train_depth_v3.py --repo-root . --output outputs/models/depth_semantic_v3_reproduction
```

## Storage cleanup scope

Only explicitly inventoried regenerable files are deleted: disposable pytest
fixtures/caches, superseded staging renders, superseded archived MP4/PNG displays,
and extra per-rep PNG previews in current video folders. Each current MP4 and its
first, final and registry-linked previews are retained. Video render manifests
describe what was originally produced; `media_inventory_after_cleanup.json` records
which redundant previews were later removed. No scores or frozen predictions change.

Raw recordings, datasets, all pose caches, training CSVs, model checkpoints,
human reviews, current videos, source code, and course baseline/TCN/ball-evaluation
results are retained. The cleanup plan records exact paths, hashes, reasons and
allowed directory boundaries before deletion; completion records actual bytes.
Archived display media are removed only after verifying reconstruction inputs.
No Git commit, push, merge, or git clean is performed.
