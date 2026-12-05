"""Small exercise and future pose-processing interfaces; no learned models."""
from dataclasses import dataclass, field
from typing import Callable, Protocol
import math
from .pose import PoseData


@dataclass(frozen=True)
class Options:
    min_visibility: float = 0.5
    max_gap_s: float = 0.15
    smooth_s: float = 0.33

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.min_visibility,self.max_gap_s,self.smooth_s)):
            raise ValueError("Options must be finite")
        if not 0 <= self.min_visibility <= 1 or self.max_gap_s < 0 or self.smooth_s <= 0:
            raise ValueError("Invalid visibility/gap/smoothing option")


@dataclass
class Supplement:
    filename: str
    level: str
    fields: tuple
    rows: list
    validator: Callable


@dataclass
class ExerciseResult:
    boundaries: list  # rep_id,start_frame,end_frame,complete; [start,end)
    events: dict = field(default_factory=dict)
    supplements: list = field(default_factory=list)
    parameters: dict = field(default_factory=dict)


class ExerciseModule(Protocol):
    NAME: str

    def analyze(self, pose: PoseData, frames: list, options: Options) -> ExerciseResult: ...


class PoseTransform(Protocol):
    """Future correction seam. Never overwrite raw cache or its observation masks.

    Current schema supports observed-coordinate corrections; imputing unobserved
    joints will require additional provenance fields before enabling a model.
    """
    def __call__(self, pose: PoseData) -> PoseData: ...
