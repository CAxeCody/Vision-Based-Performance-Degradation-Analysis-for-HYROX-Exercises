# Review Wall Ball hand position

This optional check highlights frames where the vision model describes both hands as overhead and the raw pose shows one sufficiently visible hand below eye height. Open the flagged frame to assess the discrepancy. A pose conflict withholds that arm assertion. An unflagged visual claim still requires review.

## Run on an existing comparison

Start with a Wall Ball shared run and its frame-state comparison. The [event review guide](WALL_BALL_EVENT_REVIEW.md) gives the video, preparation and comparison commands. Copy the comparison folder printed by the final command and run the following from the repository root.

```powershell
.\.venv-phase1\Scripts\python.exe -B src/review_wall_ball_arm_evidence.py --comparison-dir "PATH_TO_COMPARISON_FOLDER"
```

The default reads `events_dense`. Pass `--method events_sparse` to use the frozen sparse results. The run manifest locates the original MediaPipe cache. If the cache moved, `--pose-cache` accepts an identical copy verified by its hash. Each invocation writes a new review under `outputs/wall_ball_arm_evidence`. Open its `index.html` to see the original and reviewed crossing intervals and links to conflicting target or reference frames. The JSON includes the original and reviewed state, image hash, source time when available and the anatomical side that supplied the evidence.

The check reuses the original event aggregation and the view exclusions. It verifies image and pose identities and reproduces the original target event results before reporting a revised crossing. Pose inference, frame-model inference, segmentation and training are unnecessary for this step.

## Interpretation

On an upright image the reference is the lower eye plus a margin of 10% of the vertical eye-to-shoulder separation, with a 2 px minimum. A side supplies counterevidence only if its wrist, thumb, index and pinky estimates all lie below that line. Those points and the bilateral head/shoulder reference must be in frame with raw visibility of at least 0.70. Unavailable landmarks supply no counterevidence. Other states are preserved and no positive overhead state is created by the rule.

In the course pilot, seven of eight previously identified wrong assertions in one teaching sequence were withheld. In a separate original recording, the local model produced five unsupported and four supported overhead assertions among 13 visually clear frames. The check withheld all five unsupported assertions and kept all four supported ones. Fourteen additional frames were ambiguous on visual inspection. These were assistant source-frame checks. Claims about true shoulder or arm onset, throw quality, fatigue and coaching benefit require separate evaluation.
