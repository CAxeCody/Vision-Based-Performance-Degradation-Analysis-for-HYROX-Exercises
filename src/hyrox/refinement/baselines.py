"""Raw, full internal linear interpolation and the shared bounded interpolation."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np
from ..signals import interpolate_short_gaps
from .data import PoseSequence, frozen_array


@dataclass(frozen=True)
class RefinedPose:
    """Separate derived data. Confidence never replaces source visibility."""
    source: PoseSequence
    xy: np.ndarray
    available: np.ndarray
    imputed: np.ndarray
    corrected: np.ndarray
    prediction_confidence: np.ndarray
    method: str
    producer_kind: str  # raw, interpolation, model

    def __post_init__(self):
        xy=frozen_array(self.xy,float)
        shape=self.source.observed.shape
        if xy.shape!=self.source.xy.shape or np.isinf(xy).any():
            raise ValueError("Derived coordinates must match input layout")
        finite=np.isfinite(xy)
        if np.any(finite[...,0]!=finite[...,1]):
            raise ValueError("Derived points need two finite coordinates or two NaNs")
        for name in ("available","imputed","corrected"):
            value=np.asarray(getattr(self,name))
            if value.dtype!=np.bool_ or value.shape!=shape:
                raise ValueError("Explicit boolean provenance masks required")
            object.__setattr__(self,name,frozen_array(value,bool))
        if not np.array_equal(self.available,finite.all(axis=-1)):
            raise ValueError("Availability does not match derived coordinates")
        if not np.array_equal(self.imputed,self.available & ~self.source.observed):
            raise ValueError("Imputation must identify newly available input points")
        changed=self.available & self.source.observed & np.any(xy!=self.source.xy,axis=-1)
        if not np.array_equal(self.corrected,changed):
            raise ValueError("Corrections must identify modified source observations")
        confidence=frozen_array(self.prediction_confidence,float)
        if confidence.shape!=shape or np.isinf(confidence).any() or np.any(np.isfinite(confidence)&((confidence<0)|(confidence>1))):
            raise ValueError("Prediction confidence must be [0,1] or NaN")
        if np.any(np.isfinite(confidence)&~self.available):
            raise ValueError("Unavailable predictions cannot have confidence")
        if not self.method or self.producer_kind not in {"raw","interpolation","model"}:
            raise ValueError("Explicit method and producer kind required")
        object.__setattr__(self,"xy",xy)
        object.__setattr__(self,"prediction_confidence",confidence)


class PoseRefiner(Protocol):
    """Phase 3B model contract. The inference signature has NO reference target."""
    def __call__(self, source: PoseSequence) -> RefinedPose: ...


def derived_pose(source,xy,method,producer_kind,prediction_confidence=None):
    xy=np.asarray(xy,dtype=float)
    if xy.shape!=source.xy.shape:
        raise ValueError("Derived coordinate layout must match the input sequence")
    available=np.isfinite(xy).all(axis=-1)
    imputed=available & ~source.observed
    corrected=available & source.observed & np.any(xy!=source.xy,axis=-1)
    confidence=np.full(source.observed.shape,np.nan) if prediction_confidence is None else prediction_confidence
    return RefinedPose(source,xy,available,imputed,corrected,confidence,method,producer_kind)


def recover(sequence,method="raw",*,max_gap_s=0.15):
    if method not in {"raw","linear","bounded"}:
        raise ValueError("Unknown baseline")
    if not np.isfinite(max_gap_s) or max_gap_s<0:
        raise ValueError("Nonnegative bounded gap duration required")
    output=np.where(sequence.observed[...,None],sequence.xy,np.nan).copy()
    if method!="raw":
        maximum=len(output) if method=="linear" else int(max_gap_s*sequence.metadata["fps"])
        # Same shared interpolation function, no smoothing; edges remain missing.
        for joint in range(output.shape[1]):
            for axis in range(2):
                output[:,joint,axis],_=interpolate_short_gaps(output[:,joint,axis],maximum)
    return derived_pose(sequence,output,method,"raw" if method=="raw" else "interpolation")
