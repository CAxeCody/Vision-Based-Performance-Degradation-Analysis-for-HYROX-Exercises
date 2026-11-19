# Separate proposed experiment: camera viewpoint correction

Planning only. No geometry, pose cache or production behavior is changed.

## Question and identifiability

Can a constrained **planar-motion, weak-perspective** model reduce oblique-view
knee/hip angle error, while identifying cases where it cannot be trusted?
Standing references and bone ratios alone cannot generally recover the true
camera or 3D angles. Standing legs are nearly vertical and provide little
information about horizontal foreshortening/yaw. Camera yaw, motion outside the
assumed plane, subject shape and landmark errors can explain the same image.
Bone-length constancy belongs in 3D: projected 2D bone lengths legitimately vary.
Never force every 2D segment to its standing length.

This is consistent with the ambiguity discussed in the primary
[ICCV 2021 monocular-pose paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Yu_Towards_Alleviating_the_Modeling_Ambiguity_of_Unsupervised_Monocular_3D_Human_ICCV_2021_paper.pdf).
Bone priors can constrain a solution, not establish that the recovered pose is
unique or anatomically correct.

## Explicit first-stage assumptions

Static camera, calibrated or negligible lens distortion, approximately fixed
subject depth (weak perspective), known camera roll/vertical, and motion within
a sagittal plane whose orientation is constant over a clip. No subject turning,
large perspective variation or severely foreshortened near-frontal motion.
Standing provides a tentative body-scale/bone-ratio reference, not guaranteed
true gravity or a guarantee that knees/hips are fully extended. Scene verticals
or a calibration board are preferable for roll. Wide-angle distortion requires
camera calibration; bone ratios cannot safely replace lens calibration.

After roll removal, ideal planar weak-perspective coordinates satisfy
`u = s*cos(theta)*X + tx`, `v = s*Y + ty`, where theta is yaw away from the
side-on view. Under those assumptions, divide horizontal displacement by
cos(theta) before calculating angles. Uniform scale/translation do not affect
angles. As cos(theta) approaches zero the correction amplifies noise and becomes
ill-conditioned: abstain rather than report a highly uncertain corrected angle.

This formula is a feasibility model, not a proposed automatic production fix.
General perspective, camera elevation and out-of-plane movement break it.

## Minimum experiment, in order

1. **Known-geometry feasibility:** generate explicitly synthetic articulated
   sequences with known true angles and constant 3D segment lengths. Project
   yaw 0/15/30/45/60/75 degrees, multiple pitch/roll values and camera distances.
   Include both ideal planar motion and deliberately violated assumptions.
   Add landmark noise, occlusions and incorrect bone ratios. This is controlled
   simulation, not evidence of real-video accuracy.
2. **Compare baselines:** raw pixel angles; roll-only correction; oracle yaw
   correction (upper-bound diagnostic, uses known camera); estimated yaw with
   reference bone ratios; estimated yaw plus multi-frame consistency. Keep the
   oracle clearly separate from deployable estimates.
3. **Fit calibration only:** estimate one clip-level orientation from dedicated
   standing and varied-motion calibration frames, using robust visibility-weighted
   bone consistency. Fit subject ratios separately if independently measurable;
   otherwise vary plausible ratios and report sensitivity. Avoid fitting both
   unconstrained bone lengths and camera yaw and calling it a determined solution.
   Freeze estimates before evaluating withheld motion frames.
4. **Real validation:** obtain synchronized side-on/oblique footage and preferably
   calibrated multi-view/mocap supervision. A side-on 2D view is only a conditional
   planar reference, not universal 3D truth. Keep calibration and evaluation trials
   separate, then test a new participant/camera. Penn Action's single-view 2D labels
   alone cannot establish true angle correction accuracy. The current Wall Ball
   clip has no independent 3D-angle truth, so use it only for qualitative inspection.

Suggested course scope: 2-3 consenting volunteers, 2 camera angles recorded
simultaneously, 5-10 controlled squats per trial, a short calibration trial and
a separate test trial; start with squat motion before extending to throwing.
If these data are unavailable, stop at simulation and state the limitation.

## Evaluation and stopping conditions

Report knee/hip angle MAE/bias, ROM error, error versus viewpoint, uncertainty
coverage, and abstention rate. Report errors on all identifiable cases and
separately on difficult cases rather than quietly dropping failures. Measure
bone-length variation as a consistency diagnostic, not an accuracy surrogate.
Only report downstream bottom/boundary errors against independently labeled
events. Include sensitivity to reference-pose errors, bone ratios, pitch,
out-of-plane motion and missing landmarks.

Select regularization/abstention rules on simulation development data and real
calibration/validation trials, not held-out test results. If corrected angles
worsen under modest assumption violations, prefer raw 2D angles with viewpoint
warnings over an unsupported correction. A 3D-looking skeleton is not validation.

## Future interface, if justified

Keep raw and corrected pixel-space variants side by side, with camera assumptions,
calibration-frame IDs, parameter uncertainty, source and abstention reasons.
Use the optional pose-transform seam only after compatibility tests; do not
overwrite original observations/visibility or represent corrected points as
new measurements. Common geometry still computes angles on the supplied
coordinate variant. No implementation or 3D reconstruction is authorized by
this planning document alone.
