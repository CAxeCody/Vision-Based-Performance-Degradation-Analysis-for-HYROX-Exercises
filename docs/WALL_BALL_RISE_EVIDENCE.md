# Wall Ball timing evidence and review

The December 4 study adds a source-linked replay of a Wall Ball rise and tests
what the current local vision model can recognize. The default shared pipeline
continues to produce its existing frame and repetition exports. The optional readout
uses an existing raw-pose analysis and a frozen set of review cases.

## Start here

From the repository root, open the local files below.

| Purpose | File |
| --- | --- |
| Independent catch and descent review on five previously selected targets | Five-cycle form (local artifact: `outputs/aqa_events_20261203/human_review_five_v2/index.html`) |
| Source-only body rise and arm lift review on three new targets | Three-cycle form (local artifact: `outputs/aqa_events_20261203/rise_sequence_study/blind_rise_three/index.html`) |
| Qualified review of coaching descriptions | Two-stage reviewer form (local artifact: `outputs/aqa_events_20261203/rise_sequence_study/coaching_review/index.html`) |
| Measurements, teaching examples, original frames and comparisons | Study report (local artifact: `outputs/aqa_events_20261203/rise_sequence_study/summary/index.html`) |

An independent reviewer should complete their source-only form before reading the results.
The two event forms can be completed by different people. They ask for timing brackets
and have an uncertainty option. The coaching form asks a reviewer with relevant
experience to judge each source first, then examine the descriptions in anonymized
order. Wording can still provide clues about which method produced a description.

## Data and results

- Two new public workouts contributed 60 candidate cycles inspected at four phase
  frames per cycle. The [fixed rear-oblique recording](https://www.youtube.com/watch?v=DwSvaybkLQE)
  contained 34 pipeline bottoms over the publisher countdown from 144 to 110. All
  33 fully observed intervals between changes contained one bottom. The original
  clock advanced consistently with playback at four checked times. This evidence
  supports alignment to this particular on-screen count. The [low oblique recording](https://www.youtube.com/watch?v=q80MgDO1GCw)
  contributes 26 candidates reserved for later evaluation. Its playback speed has
  weaker evidence. These recordings contain gym workouts. HYROX competition
  judging and cross-subject independence have not been established.
- Three preselected targets on the new prospective recording bring the frozen
  comparison to 12 prospective targets across three original uploads. All four
  existing arms used the same target/reference identities. All 12 deterministic
  descriptions were available. The existing image selector chose the same return-wait
  category for all 12. The sparse frame-state method retained 24 of 72 event slots,
  and dense retained 53. Six possible slots include bottom, which both leave open.
  On the same 24 returned slots, mean widths were 0.250 and 0.086 s. The count
  measures coverage and the widths describe the sampling brackets.
- The optional pose readout measures fractions of the local, observed knee/hip
  extension and shoulder-relative wrist lift. Source timestamps and endpoint
  images make intervals replayable. Local sampling, visible excursion, missing
  samples and smoothing stability can cause a measurement to be withheld. All three
  new target-minus-reference timing ranges included zero. Each comparison concerned
  two repetitions of the same athlete. No validated ideal reference was used.
- On seven development targets, an assistant reviewed original frame strips.
  Knee and hip 20% markers fell an average of 0.167 and 0.178 s after the visual
  onset, respectively. On the same five targets with both arm markers, the dense
  posture crossing differed from visual onset by 0.038 s on average (absolute
  midpoint difference) and wrist progress by 0.048 s. Two other wrist markers
  were withheld. In a signal-domain control that shifted the recorded wrist trace
  within each rep, 13 of 28 pairs resolved. All 13 recovered the imposed shift
  within a frame. These diagnostics distinguish movement progress, onset and
  uncertainty. They do not establish timing accuracy on independent human labels.
- An edited [CrossFit teaching video](https://media.crossfit.com/cf-video/CrossFit_Wallball.mov)
  contains publisher-described examples of catching then squatting and standing
  before a separate throw. With titles/captions masked, neither the 8-frame nor
  the 24-frame sheet recovered either intended sequence. Processing the same image
  tiles individually also produced zero complete sequences. This second test used
  96 tile reads on 72 unique source frames. In a third excerpt with no issue label,
  the model called eight neighboring hands-at-face frames above head. Removing the
  permanent upper banner also obscures the head/ball in some other frames.
  These are selected development examples from one edited upload. Source playback
  seconds cannot serve as physical pause durations here.

## Run the optional tools

Use an existing prepared event review from the same machine. Source files, timestamps
and case hashes must still match. Each invocation below writes a fresh result directory.

```powershell
$study = 'outputs/aqa_events_20261203/rise_sequence_study'
$cases = Get-Content "$study/WBWEB14/evaluation_cases.json" -Raw | ConvertFrom-Json
.\.venv-phase1\Scripts\python.exe -B src/review_wall_ball_rise.py --prepared-dir $cases.prepared_dir --output-root outputs/wall_ball_rise_review
```

To evaluate a returned rise/arm form, use the actual exported file path. Repeat
`--annotations` for a second reviewer. Timing comparisons and coverage are reported
per reviewer. Agreement uses case/event pairs actually checked by both reviewers
and gives the status pairs, bracket widths and differences on jointly observed events.
The earlier five-case catch/descent form has its own [evaluator instructions](AQA_EVENT_EXTENSION_20261204.md).

```powershell
.\.venv-phase1\Scripts\python.exe -B src/evaluate_wall_ball_rise.py --manifest "$study/blind_rise_three/manifest.json" --frozen-result "$study/WBWEB14/frozen_result.json" --annotations "$env:USERPROFILE/Downloads/wall_ball_rise_event_checks.json" --output-root outputs/wall_ball_rise_evaluation
```

The optional coach form can be scored offline using the archived study tool.
Each result has denominators for presented and rated descriptions. The per-method
output retains uncertain and generic ratings, plus useful replays, useful corrections
and unnecessary corrections. These are reviewer judgments from one recording.

```powershell
.\.venv-phase1\Scripts\python.exe -B "$study/reproduction/advice_review.py" score --review "$env:USERPROFILE/Downloads/wall_ball_coaching_review.json"
```

The study report was produced with zero returned independent event labels and zero
qualified coaching reviews. Official timing errors, issue sensitivity and coaching
benefit are pending. A prospective recording used to guide the next design change
should move into development for that iteration. WB13 remains reserved.

All 400 official tests passed. An isolated browser exercised both review flows
and playback of the original source. The integrity check verified 118 preexisting
project files and ten pose caches. Source media remain local.
