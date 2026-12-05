# Run the Wall Ball demo in VS Code

For a first look, open the [saved chart and text](../results/wall_ball_aqa/README.md). To reproduce the numerical analysis from shipped data, follow the [AQA handoff](../docs/AQA_HANDOFF.md).

For a new raw-video run, install the demo dependencies in your Python 3.10/3.11 environment:

```shell
python -m pip install -r requirements-validity.txt -r requirements-visualization.txt ipykernel matplotlib imageio-ffmpeg
```

Open `demo/Wall_Ball_Demo.ipynb` in VS Code with the Jupyter extension and select that Python kernel. Add your own video to `demo/input/reviewed/` after checking the camera follows the same athlete. For uncertain footage use `demo/input/`. Select **Run All**. If several files are present, set `VIDEO` to a filename in the first code cell. The optional visual review uses a running local Ollama service with `qwen3-vl:4b-instruct`; set `use_model=False` in the first cell for a pose-only run.

Each run creates a new folder under `outputs/demo_results/` with three files.

| File | What you see |
| --- | --- |
| `01_annotated.mp4` | Full video with the pose skeleton and English squat-depth counts. Green means sufficient, yellow is a borderline pass, and red means insufficient depth. |
| `02_quality_and_speed.png` | One figure aligned by repetition. Depth is the 2D hip–knee height difference at the bottom relative to torso length. Coordination is the mean gap between normalized knee and hip opening during the rise. Speed is repetitions per minute from consecutive squat bottoms on the original video clock. |
| `03_coaching.txt` | Up to three suggestions with a repetition comparison or a replay time. Model status and technical details are kept in the run record. |

The suggestions can point to the rise even when the ball disappears. A saved visual review can select a short window for watching the hands or torso. The marks can be a few frames early, so the suggestion opens a wider interval. On a reviewed upload without those marks, the demo can highlight when the tracked wrist reaches 20% of its upward travel relative to the shoulder. Missing landmarks, an uncertain view or unstable timing leave the cue unavailable.

The chart describes two observable aspects of form. Target contact and whole-rep validity are evaluated separately. Changes across camera cuts, excluded repetitions and unavailable timing are left unconnected. A local visual observation can justify replaying a moment even when there is insufficient evidence for a technique correction.

If you already have the original project sample locally, the notebook can also use `data/wall_ball1.mp4`. The analysis uses the existing coach, frozen depth MLP and content-matched MediaPipe pose cache. If exact-match saved reviews exist, the default can reuse their segmented repetitions and evidence. For fresh segmentation, set `reuse_review=False` in the first code cell.

The kernel needs IPython. The analysis subprocess uses the project environment (`.venv-phase1`, then `.venv`, then the current interpreter), or the executable named by `HYROX_PYTHON`. Use the project's Wall Ball dependencies and a local Ollama service with `qwen3-vl:4b-instruct` for visual review. For portable video playback use FFmpeg with libx264 on PATH, or set `HYROX_FFMPEG`. The notebook also supports `imageio-ffmpeg` in the kernel. The inline video is silent for VS Code compatibility. Open the full MP4 for source audio when available. For previews larger than 32 MiB the notebook displays a poster and a link to the full MP4.

For reproducibility, the original CSVs, review evidence, model status and the plotted measurements remain under `outputs/wall_ball_demo/`. The audience-facing result folder contains only the three files above.
