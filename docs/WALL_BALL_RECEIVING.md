# Reviewing the return of the Wall Ball

The coach can now report where to replay a bend and where the ball appears to reach the hands. These are separate events. On short image sheets the model often called an unseen return a normal wait. The coach now withholds both waiting and reset cues from that selector alone. Its raw response remains available in the run's `model/` directory.

## From a video

Run the usual entry from the project root. Use `--view-reviewed` once you have checked athlete identity and the camera view. It uses a matching raw pose cache when available.

```powershell
python src/run_wall_ball_coach.py --video "D:/clips/set.mp4" --view-reviewed --model qwen3-vl:4b-instruct
```

Open the generated `report.html`. A quantitative change in the time before substantial knee flexion can be worth replaying even when its cause is unknown. This command runs the paired image selector. It needs the installed local vision service for that optional step.

## Attach a closer look at the same repetitions

The first run's `manifest.json` gives the analysis directory, reviewed view file and raw cache. Prepare the same rep selection and keep one source group for all excerpts from the same recording. The following example prepares a development recording. Use the registered split for an existing research recording.

```powershell
$video = 'D:/clips/set.mp4'
$run = Get-Content 'path/to/coach-run/manifest.json' -Raw | ConvertFrom-Json
python src/run_wall_ball_event_review.py prepare --video $video --analysis-dir $run.source_analysis --review-config $run.review_config --source-group-id original_set_01 --split development --limit 3
python src/run_wall_ball_event_review.py compare --prepared-dir 'path/to/prepared-run' --methods events_sparse events_dense
python src/run_wall_ball_coach.py --video $video --pose-cache $run.raw_cache_path --analysis-dir $run.source_analysis --review-config $run.review_config --receiving-comparison 'path/to/comparison-run' --max-visual-reps 3
```

The compare command needs the installed local model. The final command reuses its saved classifications and opens no model connection. The coach checks the source video, shared tables, view review, target and reference boundaries, image receipts and model protocol. Partial coverage is supported for matching rep pairs. A standalone sparse/dense replay is also available via `python src/review_wall_ball_receiving.py --comparison-dir 'path/to/comparison-run'`.

## Reading a result

- **Bend before apparent overlap.** Replay the listed target timestamps and follow the returning ball into the hands. A hip or knee bend in an image and the projected knee's 10% progress threshold usually identify different instants. Neither measures physical contact.
- **Upright samples while holding the ball.** The report gives the supported sample span and largest unsampled gap. Receiving is timed only when its own transition is visible. The observation alone gives no basis to shorten a pause.
- **Unresolved.** A hidden catch, overlapping event intervals or inconsistent event order can prevent interpretation. An unusable reference can also invalidate a comparison. Athlete identity errors take priority.

The structured receiving record is in `coaching.json`. `player_intervals_s` refers to the input clip displayed in the coach. Underlying `source_time_interval_s` values use the original recording clock if a source mapping was supplied. Depth classifications and target-contact checks keep their own evidence.

The comparative experiment includes original footage, masked controls and a real user-video run. Local study and results (local artifact: `outputs/aqa_events_20261203/receive_evidence_20261204/RESULTS.md`)

## Reviewing the ascent in the same report

Use `--event-comparison` in place of `--receiving-comparison` in the command above to include both phases. Both options read the saved image classifications. The athlete report opens the analyzed video and identifies the corresponding repetition. The ascent section shows when the body appears near upright and when the hands appear above the head. Each time range has corresponding target frame numbers in `coaching.json`. The video link includes a short interval around the available markers so the movement can be followed at normal speed.

When only one marker is visible, the report gives its time and leaves the order unknown. If both time ranges overlap or touch, it leaves their order unresolved. Reaching these positions alone cannot establish the onset of arm movement or an unnecessary pause. The range of a valid signed difference is computed as hands minus body. The saved model responses, previous reports and independent annotation protocol remain available for comparison. Paired explanation results (local artifact: `outputs/aqa_events_20261203/ascent_explanation_20261204/RESULTS.md`)

The combined replay also checks the raw pose from this exact analyzed video when the image classifier places both hands above the head. A visible wrist and fingertips below eye height on either side can contradict that label. The report links a conflicting target frame to inspect and gives the original and reviewed time ranges if they differ. Missing landmarks supply no counterevidence. Conflicts in the earlier reference repetition stay separate from the target. The receiving-only option continues to read the original receiving markers. [Anatomical check and visibility criteria](WALL_BALL_HAND_EVIDENCE.md)

With a sparse comparison alone, a model suggestion of a separate arm push opens a replay question. Judge the relative timing from the source footage. The coaching JSON retains the original selector pattern so that this decision can be audited.
