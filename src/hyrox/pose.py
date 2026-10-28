"""Lossless raw MediaPipe image-landmark cache, keyed by video and inference config."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import os
import uuid
import numpy as np

POSE_CONFIG = dict(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                   min_detection_confidence=0.5, min_tracking_confidence=0.5)


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class PoseData:
    landmarks: np.ndarray  # [frame,33,4]: x_norm,y_norm,z_model,visibility
    detected: np.ndarray
    metadata: dict
    cache_path: Path


def validate_pose(data):
    n = len(data.landmarks)
    if data.landmarks.shape != (n, 33, 4) or data.detected.shape != (n,) or data.detected.dtype != np.bool_:
        raise ValueError("Invalid pose cache shape")
    meta = data.metadata
    if n == 0 or meta["decoded_frames"] != n or meta["width"] <= 0 or meta["height"] <= 0:
        raise ValueError("Invalid pose metadata")
    if not np.isfinite(meta["fps"]) or meta["fps"] <= 0:
        raise ValueError("Invalid FPS")
    if np.isinf(data.landmarks).any():
        raise ValueError("Infinite cached landmark")
    if not np.isnan(data.landmarks[~data.detected]).all():
        raise ValueError("Undetected frames must retain missing landmarks")


def load_pose_cache(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        data = PoseData(archive["landmarks"], archive["detected"],
                        json.loads(str(archive["metadata"].item())), path)
    if data.detected.dtype != np.bool_:
        raise ValueError("Invalid pose detection mask")
    validate_pose(data)
    return data


def get_pose(video, cache_dir, config=None):
    """Reuse a validated cache; only a miss imports OpenCV and invokes MediaPipe."""
    video, cache_dir = Path(video).resolve(), Path(cache_dir)
    settings = dict(POSE_CONFIG)
    if config:
        if set(config) - set(settings):
            raise ValueError("Unknown MediaPipe setting")
        settings.update(config)
    identity = dict(cache_version=1, source_sha256=file_hash(video),
                    mediapipe_version=version("mediapipe"), opencv_version=version("opencv-contrib-python"),
                    config=settings)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"pose-{key}.npz"
    if path.exists():
        data = load_pose_cache(path)
        if any(data.metadata.get(k) != v for k, v in identity.items()):
            raise ValueError("Cache provenance mismatch")
        return data

    import cv2
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError("Legacy Pose API required: install requirements.txt using Python 3.11")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video}")
    frames, detections = [], []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Missing valid constant-FPS video metadata")
        with mp.solutions.pose.Pose(**settings) as estimator:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                result = estimator.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                observed = result.pose_landmarks is not None
                values = np.full((33, 4), np.nan, dtype=np.float64)
                if observed:
                    values[:] = [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark]
                frames.append(values)
                detections.append(observed)
    finally:
        cap.release()
    metadata = dict(identity, source_name=video.name, width=width, height=height, fps=fps,
                    decoded_frames=len(frames), timestamp_method="frame_index / fps (CFR assumed)",
                    coordinate_space="MediaPipe normalized image landmarks; z is not metric depth",
                    landmark_names=[p.name for p in mp.solutions.pose.PoseLandmark])
    data = PoseData(np.asarray(frames), np.asarray(detections, dtype=bool), metadata, path)
    validate_pose(data)
    # Publish a complete file without replacing a pre-existing cache (including racing writers).
    temporary = cache_dir / f".pose-{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, landmarks=data.landmarks, detected=data.detected,
                                metadata=json.dumps(metadata, sort_keys=True))
        try:
            os.link(temporary, path)
        except FileExistsError:
            return load_pose_cache(path)
    finally:
        temporary.unlink(missing_ok=True)
    return data
