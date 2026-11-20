# Video depth scoreboard

The optional overlay puts a translucent dark panel in the upper-right corner.
It shows video time (`mm:ss.cc`), current Rep ID, and cumulative green/yellow/red
depth counts with readable TrueType text. Unverified depth has its own count.
The original frame is not cropped and its resolution and FPS are retained.

The displayed categories are **Fully Valid** (green), **Borderline Valid** (yellow),
and **Invalid** (red), explicitly scoped to squat depth. Pending and Unverified
remain separate states. Source labels such as Manual review / Model estimate are
hidden from the video; human overrides and their provenance remain in the data.
An animated stick skeleton uses the existing raw pose cache, with no new inference.
Bones with missing, off-image, or visibility-below-0.7 endpoints are omitted.
The skeleton follows the current depth color (cyan before the bottom decision).

Counts use the final `depth_color` in the selected assessment, including human
overrides. Each accepted Rep increments exactly once at its detected bottom.
Before that frame the current result is Pending; between reps the last result
remains visible. These are **offline depth counts**, not a live inference demo or
confirmed full-valid Wall Ball counts. Yellow means acceptable-borderline depth.
Candidates excluded by existing segmentation are not inserted by the renderer.

## Render existing results without repeating pose estimation

```powershell
.\.venv-phase1\Scripts\python.exe -B src/render_wall_ball_video.py --video <video.mp4> --assessment-dir <assessment-directory>
```

Video, pose-cache hashes, row identities, FPS and frame boundaries are checked.
The source cache referenced by the assessment must remain available. A new versioned
directory under `outputs/wall_ball_videos/` contains `annotated.mp4`, bottom-frame
preview PNGs, a final preview, and `render_manifest.json` with counts and provenance.

## Analyze and export in one command

```powershell
.\.venv-phase1\Scripts\python.exe -B src/run_wall_ball_assessment.py --video <video.mp4> --depth-checkpoint outputs/models/depth_semantic_v3/semantic_mlp_seed5810_final.pt --view-reviewed --overlay-video
```

Add `--evidence-reviews <review.json>` for human corrections and the existing ball
arguments when available. Only use `--view-reviewed` after checking view/subject.
Adding the overlay does not change segmentation or shared output schemas.

The renderer requires Pillow (`requirements-visualization.txt`); the existing local
environment already has it. Arial on Windows and DejaVu Sans on Linux are located
automatically. Standalone `--font <font.ttf>` overrides font selection.

When local FFmpeg is available, output uses H.264 and includes the source's first
audio stream if present (AAC encoding). Use standalone `--ffmpeg <executable>` or
assessment `--overlay-ffmpeg <executable>` to choose it. Otherwise OpenCV produces
a **silent MPEG-4 analysis copy**, recorded explicitly in the manifest. There are
no automatic downloads. The original video/audio are never modified. Timing uses
the existing CFR `frame/fps` convention; variable-rate recordings require separate
timebase preparation before claiming exact audio/event alignment.
