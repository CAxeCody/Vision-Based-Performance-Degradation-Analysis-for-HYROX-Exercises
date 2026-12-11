# Lunge AQA review snapshot

- [Open the report](example/report.html)
- [Annotated AQA video](example/annotated.mp4) / [preview](example/preview.png)
- [Measurements plot](example/quality_trends.png)
- [Full assessment](example/assessment.json) / [metric findings](example/findings.csv)
- [Actual dataset inventory](example/dataset_inventory.json)
- [Checks](verification.json) / [method and commands](../../../docs/LUNGE_AQA.md)

This adds descriptive AQA on top of the existing depth pilot, using the shared
Wall Ball comparison engine and a lunge-specific adapter. The source sl1 run,
raw cache, model and baseline segmentation were not changed.

The example has **two complete detected cycles, one per front leg**. It displays
depth, ascent/cycle time and review status but correctly abstains from trend,
reference-band and bilateral comparisons because there are too few same-leg
repetitions. This is a functional demonstration, not proof of AQA accuracy or
performance degradation. View review is inherited from the previously reviewed
sl1 assessment, not an independent quality annotation.

Local data: **15 unique videos; 66 annotation records; 58 complete annotated events**.
The fixed depth-model snapshot has 24 training, two validation and three test
samples after exclusions. Validation/test contain only green. No new labeled
AQA training set or red classifier is claimed; frames/windows are not independent
training videos. AQA accuracy requires independent issue labels and longer clips.

68 relevant regression tests passed; one cache-dependent pipeline check skipped.
All 111 rendered frames were decoded and verified at 30 FPS and 688×960 pixels;
the final depth count remains two green predictions, not two certified valid reps.
