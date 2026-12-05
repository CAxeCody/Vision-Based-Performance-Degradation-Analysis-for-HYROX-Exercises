# Replay a Wall Ball pace change

The optional pace review reads a completed [Wall Ball coach run](WALL_BALL_COACH.md). It uses the original video, the reviewed athlete and view, and the exact existing repetition boundaries. It works with a deterministic coach run as well as a run with a local vision model.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/review_wall_ball_cadence.py --coach-dir "PATH_TO_COMPLETED_COACH_RUN"
```

Open `index.html` in the printed output folder. The two replay buttons compare the first and last complete blocks within each uninterrupted group. Individual buttons jump from a knee-extension proxy to the next sustained-flexion proxy. The timestamps also work in a local video player. `rhythm.json` contains source frames, presentation times, paired measurements, withheld intervals, and the hashes of the inputs. Use `--video` for a relocated copy with the same original content. Each execution creates a new folder.

## Interpreting a change

Five consecutive periods run from the first squat bottom to the sixth. An excluded repetition breaks the sequence on both sides. An incomplete tail remains visible in the JSON. A block comparison needs two complete blocks in the same continuous span. Per-phase averages require all five underlying measurements. The source review, observed knee evidence at each bottom, original presentation clock and shared identities are checked before comparison.

The period can be divided into the rise to knee extension, extension to the next segment start, and segment start to the next bottom. Within the descent interval the existing stable flexion proxy can further separate pre-flexion and flexion. A change in the shared segment boundary redistributes time between the two adjacent measurements. The additional **extension to next sustained flexion** measurement uses the two pose markers directly. Its value is independent of the placement of the intervening boundary *while both markers are held fixed*. Smoothing, poor visibility or a different inferred marker can still change that measurement.

In the previously reviewed `cdbfc8` recording, the first and last complete blocks averaged 1.833 and 1.813 seconds per cycle. The extension-to-boundary and boundary-to-flexion components changed by −0.127 and +0.113 seconds. Elapsed time across both components changed by −0.013 seconds. Replay the two blocks before attributing a change to the athlete. Ball receipt, wall contact, exertion and the appropriateness of a coaching cue require separate evidence.

The December 4 protocol (local artifact: `outputs/aqa_events_20261203/cadence_20261204/PROTOCOL.md`) compares this five-period pace measure with a visible repetition counter in an early and a later minute of one fixed-view workout. The counter provides a cadence reference. Independent human intervals are still needed for testing receive/descent and body/arm onset timing.
