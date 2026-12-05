# Cleanup and validation record

This record describes the cleanup completed before the English documentation
update and subsequent Git publication.

## Complete backup

Before moving or editing project files, 11,647 files and 1,592 directories were
backed up, including Git, the Python environment, videos, caches, source, reports,
run records, and temporary files. Every file was verified using SHA-256.

External local backup: `C:\Users\trifo\Desktop\hyrox-shared-backup-20261028T065532Z`.

- `project.zip`: the complete project, including original paths and empty directories.
- `BACKUP_VERIFICATION.json`: the full per-file hash inventory.
- ZIP SHA-256: `a2fb1202ddd9c48799ce10dd79bf8dac8710e470277fa198c51313a25fd1e4e9`.

The first direct-copy attempt failed on an old pytest temporary-directory ACL.
No cleanup followed that failure. A ZIP was then built in the readable workspace,
verified file by file, copied outside the project, and verified again by archive
hash before cleanup started.

## Retained, archived, and removed files

Retained: the original video, raw pose cache, `.venv-phase1`, exercise-independent
modules, validated Wall Ball logic, production tests, and one shared CLI.

Archived with hash verification: five original scripts, all 21 historical results,
the original Phase 1/2 documentation and six validation runs, the old
`run_wall_ball.py` and `wall_ball_validation.py`, relevant source/test snapshots,
and original hash evidence. `archive/provenance/relocation_map.csv` has 116 entries
recording original paths, destinations, operations, and SHA-256 hashes. The former
requirements file is retained as `archive/phase1_2/requirements.txt`.

Removed: source/test bytecode, old pytest temporary outputs, four smoke runs, and
backup staging files after successful external transfer. The initial removal
covered 82 files. Subsequent verification outputs were also removed. The complete
list is `archive/provenance/deleted_regenerable_files.csv`. Historical validation
plots/reports and original data were preserved.

No Git commit, push, merge, git clean, or Git metadata edits were performed during
the cleanup itself. Git, original video/cache, and the Python environment were
compared with the backup afterward: 11,440 protected files were byte-identical.
Later Git publication is a separate, explicitly requested operation.

## Production interface changes

- One entry point: `src/run_shared_pipeline.py --video ... --exercise wall_ball`.
- Segmentation runs by default. Historical `--segment` and CSV `--boundaries`
  production modes were removed.
- Mutually exclusive `--pose-cache` supports cache-only analysis without a video
  or Archive input.
- Lightweight `contracts.py` and `pipeline.py` coordinate exercise modules;
  Wall Ball rules stay in `exercises/wall_ball.py`.
- Only Wall Ball is registered as implemented. Planned exercises fail before video IO.
- `pytest.ini` collects production tests only, excluding historical Archive tests.
- Historical CSV replay tests remain in Archive. Production tests use synthetic
  fixtures, interface checks, and optional real-cache regression.
- Normal execution performs pixel-space geometry without normalized-coordinate
  comparison reports.
- Matplotlib is no longer a direct dependency. The retained environment was not
  uninstalled; MediaPipe may still depend on Matplotlib transitively.

## Verification

**43 production tests passed**, covering common geometry/schemas/missingness,
Wall Ball segmentation/features, synthetic modules for both future exercises,
raw-data protection at the pose-transform seam, and unimplemented-exercise errors.
Synthetic contract tests are not implementations of Lunge/Burpee detectors.

A real-cache test blocks reads from Archive and historical results during analysis
and export and still produces three candidates. No `knee_angles.csv` dependency
remains. Real-cache tests explicitly skip if the local cache is unavailable; other
tests need neither videos nor historical experiments.

Video and explicit-cache execution succeeded: 213 frames, bottoms at 55/110/164,
and intervals [34,90), [90,145), [145,198). All candidates remain `unverified`, with
`target_hit=NOT_CHECKED`. `pip check` reported no broken dependencies.

Curated output: `results/wall_ball/2746e9f7bedd37f9/20261028T070734Z-fe92811e/`.

| Rep | Duration (s) | Knee raw ROM (deg) | Hip raw ROM (deg) | Max torso lean (deg) |
|---|---:|---:|---:|---:|
| 1 | 2.082254 | 137.595952 | 135.289726 | 33.373666 |
| 2 | 2.045070 | 141.334389 | 136.741535 | 33.611375 |
| 3 | 1.970704 | 139.727700 | 135.821956 | 35.066470 |

Future seams remain after raw pose extraction for refinement, and after
exercise-specific aggregation for evidence-based validity assessment. No learning
model, ball detector, validity classifier, or AQA is implemented. Current results
remain subject to 2D projection, visibility, and constant-FPS assumptions.
