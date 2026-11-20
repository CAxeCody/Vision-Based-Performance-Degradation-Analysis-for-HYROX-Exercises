# Wall Ball integration validation (2026-11-18)

This is an integration/regression check, not a new model accuracy experiment.
No training, threshold tuning, AQA, or segmentation changes were performed.

## Automated checks

The staged full suite passed **215 tests**. The installation record under
`outputs/validity_integration_install_*/` contains the original-repository rerun
log and hashes. New tests cover semantic yellow, review precedence, exact frame
joins, unmatched candidates, wrong video/run rejection, half-open boundaries,
missing/low-visibility pose, sparse/fragmented tracks, stale ball coordinates,
unreviewed target, CSRT score incompatibility, and project versus strict validity.

The real-cache CLI regression compares shared frame and rep CSV contents with the
unchanged analysis, excluding only the new run ID. Events and reliability are
byte-identical. Frozen-run mode neither re-segments nor edits source CSVs. Repeated
assessments create distinct directories. Raw cache hashes remain unchanged.

## Real-data checks

| Input | Check | Result |
|---|---|---|
| 259838 recording | Existing Rep identities/boundaries | 13 accepted reps retained |
| 259838 recording | Frozen training feature extractor versus integrated extractor | All six features identical for all 13 bottoms |
| 259838 recording | Explicit user corrections | Reps 7, 11, 12, 13 yellow (depth pass); rep 10 red (depth fail) |
| E244 recording | Existing Rep identities/boundaries | 41 accepted reps retained |
| E244 recording | 44 attributed depth labels | 41 matched; 3 retained as unmatched, no nearest-rep reassignment |
| wall_ball1.mp4 | Existing candidate segmentation | 3 reps retained |
| wall_ball1.mp4 | Existing Phase 4B ball track | Video/cache verified, observations mapped to current rep IDs |
| wall_ball1.mp4 | Target evidence | Candidate ROI remains unverified; no confirmed hits invented |

In 259838, 12.20s retains model red but resolves to human yellow; 17.47s retains
model yellow but resolves to human red; 21.00s retains model red but resolves to
human yellow. Other user corrections also retain their raw class scores. The
remaining eight reps have no explicit human label in this correction document.
Rep 2 is still an MLP-only red prediction and needs review; it is **not** a newly
established ground-truth failure. No ball evidence was supplied for this clip.

E244 labels at frames 748 (24.93s, green), 1483 (49.43s, red), and 2597 (86.57s,
yellow) refer to candidates excluded by the existing segmentation. They remain in
`review_join_audit.csv` as `UNMATCHED_BOTTOM`. A red rejected candidate is not lost,
but it cannot be counted as an accepted rep without a separate future segmentation
change. This is an explicit remaining limitation of keeping segmentation fixed.
The other two non-squat/unknown E244 candidates are not attributed as human labels.

The semantic checkpoint has 107 parameters and was already trained on 117 samples:
104 green, 5 yellow, 8 red. E244 contains training examples, so its results here are
join/regression checks, not independent accuracy. 259838 labels were provided after
seeing earlier predictions and are not a blind test. No generalization claim follows
from software tests or successful manual overrides.

## Remaining work

- Review candidate target regions and per-rep ball evidence in new videos. Until
  then, adequate depth alone does not produce project Valid.
- Complete independent ball-box annotations before claiming detector accuracy.
- Keep MLP disagreements available for review; class scores are uncalibrated and
  minority-class sample counts are small.
- Earlier timestamp-only annotations can be converted to the same review format,
  but must first be matched to their own video hash and segmentation bottom frames.
  Never silently round a timestamp into a different rep or reuse old ordinal IDs.
- Full competition evidence and shared team AQA remain separate future work.

The installation's `validation_runs.json` lists exact paths to real outputs;
depth images are sequentially decoded original frames, not model-generated images.
