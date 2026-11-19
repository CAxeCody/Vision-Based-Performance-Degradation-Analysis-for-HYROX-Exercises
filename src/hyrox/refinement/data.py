"""Versioned eight-joint pixel-space data; labels and predictions stay distinct."""
from dataclasses import dataclass
from types import MappingProxyType
import json
from pathlib import Path
import numpy as np

JOINTS = tuple(f"{side}_{joint}" for side in ("left", "right")
               for joint in ("shoulder", "hip", "knee", "ankle"))
SOURCES = {"ground_truth", "mediapipe_prediction", "model_prediction",
           "synthetic_annotation", "synthetic_prediction"}
IDENTITY = ("dataset", "video_id", "athlete_id", "action", "recording_id", "view_id")
SCHEMA = "pose8.v1"


def frozen_array(value, dtype):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PoseSequence:
    xy: np.ndarray                 # [T,8,2] pixels; low-quality finite points may be retained
    visibility: np.ndarray         # [T,8], original values; NaN means not provided
    observed: np.ndarray           # [T,8], usable source observation/annotation, NOT model fill
    timestamps: np.ndarray         # [T], seconds unless explicitly timebase='frame_index'
    metadata: dict

    def __post_init__(self):
        xy = frozen_array(self.xy, float)
        visibility = frozen_array(self.visibility, float)
        observed = np.asarray(self.observed)
        if observed.dtype != np.bool_:
            raise ValueError("observed must be an explicit boolean mask")
        observed = frozen_array(observed, bool)
        timestamps = frozen_array(self.timestamps, float)
        n = len(xy)
        if n == 0 or xy.shape != (n,8,2) or visibility.shape != (n,8) or observed.shape != (n,8):
            raise ValueError("Expected nonempty [T,8,2] coordinates and [T,8] masks")
        finite = np.isfinite(xy)
        if np.isinf(xy).any() or np.any(finite[...,0] != finite[...,1]):
            raise ValueError("A point must have two finite coordinates or two NaNs")
        if np.any(observed & ~finite.all(axis=-1)):
            raise ValueError("Observed points require finite coordinates")
        if np.isinf(visibility).any() or np.any(np.isfinite(visibility) & ((visibility < 0) | (visibility > 1))):
            raise ValueError("Visibility must be within [0,1] or NaN")
        if timestamps.shape != (n,) or not np.isfinite(timestamps).all() or timestamps[0] < 0 or np.any(np.diff(timestamps) <= 0):
            raise ValueError("Timestamps must be finite, nonnegative, strictly increasing")
        meta = dict(self.metadata)
        for key in IDENTITY:
            if key == "athlete_id" and meta.get(key) is None and meta.get("subject_identity_available") is False and meta.get("split_unit") == "clip_group":
                continue  # Explicitly unavailable identity; never invent a subject from a clip ID.
            if not isinstance(meta.get(key), str) or meta[key].strip().lower() in {"", "unknown", "unspecified"}:
                raise ValueError(f"Explicit {key} is required; do not invent missing subject IDs")
        if meta.get("source_type") not in SOURCES:
            raise ValueError("Explicit annotation/prediction source_type required")
        if type(meta.get("is_synthetic")) is not bool or meta["is_synthetic"] != meta["source_type"].startswith("synthetic_"):
            raise ValueError("Synthetic data must be explicitly and consistently marked")
        for key in ("width", "height", "fps"):
            if not np.isfinite(meta.get(key, np.nan)) or meta[key] <= 0:
                raise ValueError(f"Positive {key} required")
        if n>1 and not np.allclose(np.diff(timestamps),1/meta["fps"],rtol=1e-4,atol=1e-7):
            raise ValueError("This frame-based baseline requires CFR timestamps; resample explicitly first")
        if meta.get("coordinate_space", "pixel") != "pixel":
            raise ValueError("Canonical coordinates must be image pixels")
        if meta.get("schema_version", SCHEMA) != SCHEMA:
            raise ValueError("Unsupported pose8 schema")
        if "joint_names" in meta and list(meta["joint_names"])!=list(JOINTS):
            raise ValueError("Wrong canonical joint order")
        meta.update(schema_version=SCHEMA, coordinate_space="pixel", joint_names=list(JOINTS))
        for name,value in (("xy",xy),("visibility",visibility),("observed",observed),("timestamps",timestamps)):
            object.__setattr__(self,name,value)
        object.__setattr__(self,"metadata",MappingProxyType(meta))

    @property
    def key(self):
        return tuple(self.metadata[k] for k in IDENTITY)


def assert_aligned(first, second):
    if first.key != second.key or first.xy.shape != second.xy.shape:
        raise ValueError("Input and reference sequence identities/layouts do not match")
    if any(first.metadata[k] != second.metadata[k] for k in ("width","height","fps")) or not np.array_equal(first.timestamps,second.timestamps):
        raise ValueError("Input/reference coordinate systems or timestamps differ")


def save_sequence(path, sequence):
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream,xy=sequence.xy,visibility=sequence.visibility,
            observed=sequence.observed,timestamps=sequence.timestamps,
            metadata=json.dumps(dict(sequence.metadata),allow_nan=False))


def load_sequence(path):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data["metadata"].item()))
        if meta.get("joint_names") != list(JOINTS):
            raise ValueError("Canonical joint order mismatch")
        return PoseSequence(data["xy"],data["visibility"],data["observed"],data["timestamps"],meta)


def validate_splits(entries):
    """Split BEFORE windows/masks/views. Unknown-subject clip groups are NOT cross-subject."""
    subjects,recordings,videos={},{},{}
    for sequence,split in entries:
        if split not in {"train","val","test"}:
            raise ValueError("Split must be train, val or test")
        meta=sequence.metadata
        checks = [(recordings,(meta["dataset"],meta["recording_id"])),
                  (videos,(meta["dataset"],meta["video_id"]))]
        if meta["athlete_id"] is not None:
            checks.append((subjects,(meta["dataset"],meta["athlete_id"])))
        if meta.get('leakage_group'):
            checks.append((recordings,(meta['dataset'],'group:'+meta['leakage_group'])))
        for mapping,key in checks:
            if key in mapping and mapping[key] != split:
                raise ValueError("Data leakage: subject, recording or video crosses splits")
            mapping[key]=split


def model_input(sequence, start=0, stop=None):
    """TCN-ready [T,8,5]; no target argument, no temporal smoothing or GT normalization.

    Channels: aspect-corrected x/y, visibility, observation mask, visibility-known.
    Zeros are tensor placeholders only, accompanied by masks; source NaNs survive.
    """
    stop=len(sequence.xy) if stop is None else stop
    if not 0 <= start < stop <= len(sequence.xy):
        raise ValueError("Window must lie inside one source sequence")
    observed=sequence.observed[start:stop]
    meta=sequence.metadata
    center=np.array([meta["width"]/2,meta["height"]/2])
    coords=(sequence.xy[start:stop]-center)/max(meta["width"],meta["height"])
    coords=np.where(observed[...,None],coords,0.)
    visibility=sequence.visibility[start:stop]
    known=observed & np.isfinite(visibility)
    return np.concatenate([coords,np.where(known,visibility,0.)[...,None],
                           observed[...,None],known[...,None]],axis=-1).astype(np.float32)
