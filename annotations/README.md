# Current lunge annotations

- `sandbag_lunge_bottoms.csv`: current 66-event timing/complete/note export across 15 videos.
- `sandbag_lunge_bottoms.source.json`: source workbook hash and extraction details.
- Source of edits: `data/sandbag_lunges/manually_annotate.xlsx` (unchanged).

Depth labels and the actual feature/split training snapshot are frozen in
`results/latest_lunge/model/manual_annotations.csv` and `results/latest_lunge/model/labeled_dataset.csv`.
Old empty label templates have been removed. Initial 21-event baseline annotations
are frozen separately in `results/latest_lunge/evaluation/`.

See `docs/SANDBAG_LUNGES.md` for the full file map and commands.
