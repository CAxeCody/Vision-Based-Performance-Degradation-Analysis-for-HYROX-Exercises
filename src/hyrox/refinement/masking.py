"""Reproducible coordinate missingness. No filtering or access to hidden values."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import numpy as np
from .data import JOINTS, PoseSequence

PATTERNS={"knee":("knee",),"hip":("hip",),"ankle":("ankle",),
          "leg":("hip","knee","ankle")}


@dataclass(frozen=True)
class MaskPlan:
    sequence_key: tuple
    frame_count: int
    start: int
    stop: int
    side: str
    pattern: str
    seed: int

    @property
    def length(self):
        return self.stop-self.start

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls,data):
        return cls(**dict(data,sequence_key=tuple(data["sequence_key"])))


def joint_indices(side,pattern):
    if side not in {"left","right"} or pattern not in PATTERNS:
        raise ValueError("Use left/right and knee/hip/ankle/leg")
    return [JOINTS.index(f"{side}_{joint}") for joint in PATTERNS[pattern]]


def make_plan(sequence,length,pattern,side="left",seed=0,*,start=None,interior=True):
    if type(length) is not int or length<=0 or type(seed) is not int or seed<0:
        raise ValueError("Positive integer gap length and nonnegative integer seed required")
    joints=joint_indices(side,pattern)
    n=len(sequence.xy)
    if start is None:
        candidates=[]
        for first in range(1 if interior else 0,n-length+(0 if interior else 1)):
            end=first+length
            valid=sequence.observed[first:end,joints].all()
            if interior:
                valid &= sequence.observed[[first-1,end]][:,joints].all()
            if valid:
                candidates.append(first)
        if not candidates:
            raise ValueError("No eligible gap; choose a shorter gap or a different sequence")
        fingerprint=json.dumps([sequence.key,length,pattern,side,seed],sort_keys=True)
        derived=int.from_bytes(sha256(fingerprint.encode()).digest()[:8],"little")
        start=int(np.random.default_rng(derived).choice(candidates))
    if type(start) is not int or not 0<=start<start+length<=n:
        raise ValueError("Gap must fit inside sequence")
    if interior and (start==0 or start+length==n):
        raise ValueError("Interior experiment requires both temporal endpoints")
    return MaskPlan(sequence.key,n,start,start+length,side,pattern,seed)


def apply_mask(sequence,plan):
    if tuple(plan.sequence_key)!=sequence.key or plan.frame_count!=len(sequence.xy):
        raise ValueError("Fixed mask plan does not belong to this sequence")
    if not (type(plan.start) is int and type(plan.stop) is int and 0<=plan.start<plan.stop<=len(sequence.xy)):
        raise ValueError("Invalid fixed mask boundaries")
    joints=joint_indices(plan.side,plan.pattern)
    hidden=np.zeros(sequence.observed.shape,dtype=bool)
    hidden[plan.start:plan.stop,joints]=True
    xy=sequence.xy.copy()
    xy[hidden]=np.nan
    observed=sequence.observed.copy()
    observed[hidden]=False
    # Retain ORIGINAL visibility; artificial availability is represented separately.
    corrupted=PoseSequence(xy,sequence.visibility,observed,sequence.timestamps,
        dict(sequence.metadata,corruption="artificial_coordinate_missingness"))
    hidden.setflags(write=False)
    return corrupted,hidden
