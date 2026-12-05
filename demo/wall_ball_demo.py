"""Thin notebook interface to the project's Wall Ball coach (inference only)."""
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote


VIDEOS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose_video(root, explicit=None):
    root = Path(root)
    inbox = root / "demo/input"
    if explicit:
        supplied = Path(str(explicit).strip().strip('"')).expanduser()
        paths = [supplied] if supplied.is_absolute() else [inbox / supplied, inbox / "reviewed" / supplied, root / supplied]
    else:
        folders = (inbox, inbox / "reviewed")
        paths = sorted(p for folder in folders if folder.is_dir() for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in VIDEOS)
        # The presentation leaves a named example in the inbox for replay.
        # Prefer a new upload over that exact file, even if its name is reused.
        if len(paths) > 1:
            example = root / "data/demo_examples/wall_ball_demo.mp4"
            if example.is_file():
                paths = [p for p in paths if p.name != "Wall_Ball_Showcase.mp4" or digest(p) != digest(example)]
        if len(paths) > 1:
            raise ValueError("Multiple videos in demo/input. Set VIDEO to one filename and run again.")
        if not paths:
            paths = [root / "data/demo_examples/wall_ball_demo.mp4", root / "data/wall_ball1.mp4"]
    for path in paths:
        if path.is_file() and path.suffix.lower() in VIDEOS:
            return path.resolve()
    raise FileNotFoundError("Drop a video into demo/input or set VIDEO to its full path.")


def analysis_python(root):
    override = os.environ.get("HYROX_PYTHON")
    if override:
        exe = shutil.which(override)
        if not exe:
            raise ValueError("HYROX_PYTHON does not point to an executable.")
        return exe
    for name in (".venv-phase1", ".venv"):
        for suffix in ("Scripts/python.exe", "bin/python"):
            exe = root / name / suffix
            if exe.is_file():
                return str(exe)
    return sys.executable


def local_config(root):
    path = root / "data/demo_examples/notebook_settings.json"
    return read_json(path) if path.is_file() else {}


def find_encoder(root, config):
    path = os.environ.get("HYROX_FFMPEG") or config.get("ffmpeg")
    if path and shutil.which(str(root / path)):
        return str(root / path)
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def analyze(root, video, view_reviewed=False, use_model=True, reuse_review=True):
    root, video = Path(root).resolve(), Path(video).resolve()
    config = local_config(root)
    sha = digest(video)
    args = [analysis_python(root), "-u", str(root / "src/run_wall_ball_coach.py"), "--video", str(video), "--overlay"]
    review = config.get("reviews", {}).get(sha) if reuse_review else None
    if review:
        paths = {name: root / value for name, value in review.items()
                 if name in {"analysis-dir", "review-config", "event-comparison"}}
        if not {"analysis-dir", "review-config"} <= paths.keys() or not all(p.exists() for p in paths.values()):
            raise FileNotFoundError("The saved review is incomplete. Set REUSE_REVIEW = False for a fresh analysis.")
        for name, path in paths.items():
            args += ["--" + name, str(path)]
    else:
        if view_reviewed or video.parent == (root / "demo/input/reviewed").resolve():
            args.append("--view-reviewed")
    args += ["--max-visual-reps", str(review.get("review_limit", 3) if review else 3)]
    if use_model:
        args += ["--model", "qwen3-vl:4b-instruct"]
    encoder = find_encoder(root, config)
    if encoder:
        args += ["--ffmpeg", str(encoder)]
    parent = root / "outputs/wall_ball_demo"
    parent.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    args += ["--output-root", str(job)]
    log = job / "pipeline.log"
    with log.open("x", encoding="utf-8") as output:
        code = subprocess.run(args, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}).returncode
    if code:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
        raise RuntimeError("Pipeline failed. " + str(log) + "\n" + "\n".join(tail))
    manifests = list(job.glob("*/*/manifest.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one finished run in {job}.")
    run = manifests[0].parent
    manifest = read_json(manifests[0])
    if manifest["source_sha256"] != sha or not manifest["original_cache_unchanged"]:
        raise RuntimeError("Source/cache verification failed.")
    return run


def make_results(root, run):
    root, run = Path(root), Path(run)
    manifest = read_json(run / "manifest.json")
    destination = root / "outputs/demo_results" / (Path(manifest["source_video"]).stem + "-" + run.name)
    subprocess.run([analysis_python(root), str(root / "demo/showcase.py"), str(run), str(destination)],
                   env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"}, check=True, cwd=root)
    return destination


def show_movie(results, run, root):
    import base64
    from IPython.display import HTML, display
    source = results / "01_annotated.mp4"
    encoder = find_encoder(root, local_config(root))
    player, poster = source, ""
    if encoder:
        # VS Code's Electron supports baseline H.264 without AAC in the embedded player.
        # The full-resolution export retains any original audio.
        preview = run / "notebook_player_h264.mp4"
        if not preview.is_file():
            fd, name = tempfile.mkstemp(suffix=".mp4", dir=run)
            os.close(fd)
            temp = Path(name)
            try:
                proc = subprocess.run([encoder, "-nostdin", "-v", "error", "-y", "-i", str(source),
                    "-map", "0:v:0", "-an", "-vf", r"scale=-2:min(640\,ih)", "-r", "24", "-c:v", "libx264",
                    "-profile:v", "baseline", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
                    "-movflags", "+faststart", str(temp)], capture_output=True)
                if proc.returncode == 0:
                    temp.replace(preview)
            finally:
                temp.unlink(missing_ok=True)
        if preview.is_file():
            player = preview
        still = subprocess.run([encoder, "-nostdin", "-v", "error", "-i", str(player), "-frames:v", "1",
                                "-vf", r"scale=-2:min(480\,ih)", "-c:v", "mjpeg", "-f", "image2pipe", "-"],
                               capture_output=True)
        if still.returncode == 0 and still.stdout:
            poster = "data:image/jpeg;base64," + base64.b64encode(still.stdout).decode("ascii")
    href = quote(Path(os.path.relpath(source, Path.cwd())).as_posix(), safe="/.:")
    markup = ''
    if player.stat().st_size <= 32*1024*1024:
        data = base64.b64encode(player.read_bytes()).decode("ascii")
        markup = (f'<video controls playsinline preload="metadata" height="385" poster="{poster}" '
                  f'src="data:video/mp4;base64,{data}"></video><br>')
    elif poster:
        markup = f'<img src="{poster}" height="320" alt="First frame of the analyzed video"><br>'
    display(HTML(markup + f'<a href="{html.escape(href, quote=True)}">Open full video with original audio, if available</a>'))


def show_chart(results):
    from IPython.display import Image, display
    display(Image(filename=str(results / "02_quality_and_speed.png"), width=870))


def show_suggestions(results):
    from IPython.display import HTML, display
    items = []
    for line in (results / "03_coaching.txt").read_text(encoding="utf-8").splitlines():
        index, _, tip = line.partition(". ")
        if index.isdecimal() and tip:
            items.append(f"<li>{html.escape(tip)}</li>")
    display(HTML("<ol>" + "".join(items) + "</ol>"))
