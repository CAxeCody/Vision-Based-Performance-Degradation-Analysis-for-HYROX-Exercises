# Historical experiments

This directory preserves course Baseline/V1/V2 and Phase 1/2 experiments for
reference. Production analysis and tests do not import it or read its CSVs.

- `legacy_wall_ball/src/`: the five original scripts, unchanged.
- `legacy_wall_ball/results/`: all 21 historical CSV/PNG/video artifacts,
  including V1 results that cannot be fully regenerated from the available source.
- `phase1_2/docs/`: the three original documents in their original language.
- `phase1_2/runs/`: two Phase 1 and four Phase 2 validations, with manifests,
  reports, and plots preserved unchanged.
- `phase1_2/code/`: historical validation tools, entry points, and source/test snapshots.
- `provenance/`: original hashes, relocation/removal inventories, and backup receipt.

Historical scripts derive ROOT from their own location; they and archived tests
are not guaranteed to execute directly from these new paths. Paths recorded in
historical reports/manifests describe the original experiment locations and are
not rewritten. Restore the complete external backup into a separate workspace if
the original environment is needed. Do not mix archived code into production runs.

Historical CSV inputs have been replaced by the raw-cache pipeline. The retained
production pose cache is local to `outputs/pose_cache/` and independent of Archive.
