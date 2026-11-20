# Curated results

- [Latest Sandbag Lunge snapshot](latest_lunge/README.md): model, example video,
  training evidence and detection evaluation in one directory.
- `wall_ball/`: the retained original Wall Ball baseline result described below.

`wall_ball/2746e9f7bedd37f9/20261028T070734Z-fe92811e/` contains the post-cleanup
production run: 213 frames and three candidate repetitions. It includes common
frame/rep CSVs, Wall Ball supplements, events, reliability, and a manifest.
Raw poses remain in the local `outputs/pose_cache/`; their checksum is recorded
in the manifest.

These CSVs are outputs, not inputs to subsequent runs. Removing curated results
does not prevent analysis from an original video or raw pose cache. Historical
Baseline/V1/V2 comparison data is retained in Archive.
