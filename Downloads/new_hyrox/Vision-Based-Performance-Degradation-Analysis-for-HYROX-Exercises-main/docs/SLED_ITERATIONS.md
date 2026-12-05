# Sled Push and Sled Pull: iteration record (SL1-SL3)

**Scope and data.** All experiments below use synthetic side-view skeletons with known step/stroke
peak frames (`src/hyrox/synthetic.py`), not real sled video. They test how the algorithms behave under
controlled jitter, dropout, zoom, slowdown and stride shrink. They are not accuracy on real athletes: there
is no sled, clothing, occlusion, camera motion or real turnaround, and noise is independent Gaussian
landmark jitter. Cycle counts are matched to truth one-to-one within 3 frames on both boundaries. Each
cell uses 50 clips (SL1c: 16) with fixed seeds; reproduce with `src/sled_experiments.py --part sl1|sl2|sl3
--seeds 50` and `src/make_sled_figures.py`. Raw results are in `results/sled_iterations/`.

## Iteration SL1: Segmentation, Normalization, and Amplitude Validation

**Design.** Sleds have no discrete repetition, so a cycle is one peak-to-peak interval of the normalized
horizontal separation of the two ankles (push) or wrists (pull), divided by a video-median torso length.
We compared unfiltered peak picking with the shipped detector (0.33 s smoothing, prominence of 0.15
torso lengths, minimum spacing), replayed the same clip at three zoom levels to test the normalization,
and measured how smoothing affects the amplitude features across cadence.

**Evaluation and result.** On a 10 s clip with 19 true cycles, unfiltered peaks matched truth with no jitter
but produced 27.5 cycles at 2 px jitter (precision 0.69) and 54.6 at 5 px (precision 0.16, recall 0.46).
The filtered detector returned 19.0 cycles with precision and recall of 1.00 at every jitter level tested.
Zooming the image from 0.6x to 1.4x changed the torso length from 60 to 141 px and the peak separation from
47 to 111 px, while the normalized value stayed 0.789 and the cycle count stayed 15. The amplitude check
found a confound: at 0.33 s smoothing, peak-minus-trough amplitude fell from 0.71 to 0.49 as cadence rose
from 1.0 to 3.0 steps/s with the true stride fixed at 0.80, because smoothing rounds the trough. The peak
alone moved from 0.80 to 0.77. Smoothing at 0.1 s reduced but did not remove the confound (amplitude
0.77 to 0.70).

**Decision and limitation.** We kept the detector and 0.33 s smoothing, and switched cross-cycle
comparisons to `peak_separation_torso`. `separation_amplitude_torso` stays in the CSV with a caveat in
each manifest. A fatigue slowdown would otherwise read as a stride increase (quantified in SL3). The
normalization test is a synthetic zoom, not a real change of camera distance or perspective.

![SL1](figures/sl1_segmentation.png)

## Iteration SL2: Pose-Dropout Handling

**Design.** MediaPipe drops frames when the sled or limbs occlude the athlete. We hid 5, 10 or 20
consecutive frames (0.17, 0.33, 0.67 s) at a random position in 50 clips per cell, with 2 px jitter and a
true cycle of 0.5 s. We compared four gap-fill limits: none, the shared default of 0.15 s, 0.5 s and 1.0 s.
No new model was trained; there is no real sled data to train one, and WB2 already showed that learned
recovery did not beat interpolation on its own data.

**Evaluation and result.** With no gap all policies scored precision and recall of 1.00 and a boundary
error of about 0.5 frames. With the 0.15 s default (4 frames), none of the tested gaps were filled, so
recall was 0.905, 0.886 and 0.857 for the 5, 10 and 20 frame gaps, with precision 1.00. A 0.5 s limit
restored 5-frame gaps completely (recall 1.00, precision 1.00) but at 10 frames lowered precision to 0.989
and produced 0.20 merged two-step cycles per clip, because interpolating across a peak flattens it. The
1.0 s limit filled 20-frame gaps at recall 0.895 and precision 0.944, with 1.00 merged cycle per clip. The 20-frame
case was unchanged at 0.5 s because the gap exceeded the 15-frame limit.

**Decision and limitation.** We retained the shared 0.15 s bounded interpolation. It never creates a wrong
cycle in this test, at the cost of missing cycles that touch a gap. A merged cycle lasts about 1 s and passes the
0.25-3 s duration filter, so interpolation provides no marker we have validated for catching them; a
fill limit tied to the measured cadence is the obvious next experiment. Real occlusion is longer, patchier
and correlated with the sled position.

![SL2](figures/sl2_gap_policies.png)

## Iteration SL3: Trend Analysis, Turn Handling, and Visualization

**Design.** Per-cycle rows become a degradation view in `src/hyrox/degradation.py`. For each feature
(cycle rate, peak separation, torso lean, and elbow angle) it fits a Theil-Sen slope with a 95% interval
over cycles judged reliable, and labels the trend only if the interval excludes zero, the change over the
clip is at least 5%, and at least 8 cycles remain. Direction flips of hip travel split the clip into
lengths, and cycles near a turn can optionally be excluded. A review figure (`degradation_plot.py`) shows
points, trend line, turns and exclusions, and `run_degradation.py` writes both beside a finished run.

**Evaluation and result.** On 20 s steady clips (2 px jitter) none of the four features produced a false
trend in 50 clips. For a cadence-only slowdown (2.0 to 1.5 steps/s, stride unchanged), the cycle rate was
labeled decreasing in 50/50 clips and peak separation showed no clear trend in 50/50, while the old amplitude
feature was falsely labeled increasing in 47/50. For a 25% stride shrink at constant cadence, peak separation
was labeled decreasing in 50/50 and the rate showed no clear trend in 50/50. For steady pace with cadence dips at turnarounds
(random clip start), excluding turn cycles produced no false rate trends (0/50) but left 32% of clips below the
8-cycle minimum, versus 0/50 false trends and 6% insufficient without exclusion.

**Decision and limitation.** Length segmentation and turn times are always reported, but turn exclusion is
opt-in (`--exclude-turn-cycles`) because it cost data without reducing false trends here. The turn test
is mechanical (a scheduled direction flip and cadence dip), not a real pivot, so it says little about
real turnarounds. These trends describe image-space motion changes, not fatigue: there are no fatigue labels, trend
intervals treat cycles as independent although they are autocorrelated, and pacing, load or camera angle can
cause the same change. No composite degradation score is computed, because there is nothing to calibrate
it against.

![SL3](figures/sl3_trends_demo.png)

## Next iteration

1. Record a few real push and pull clips; annotate every step/exchange and every turn.
2. Re-run SL1-SL3 against those annotations (count error, boundary error, false-trend rate), freezing
   the thresholds first.
3. Test a cadence-aware dropout limit and a front-view fallback.
4. Only with labeled fatigue (for example early vs late laps, or reported effort) fit a degradation score.
