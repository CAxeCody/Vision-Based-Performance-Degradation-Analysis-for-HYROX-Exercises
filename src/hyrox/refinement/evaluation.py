"""Reference-only evaluation, with explicit denominators and no invented events."""
import math
import numpy as np
from ..geometry import angle_deg
from .data import JOINTS, assert_aligned

ANGLE_JOINTS={f"{side}_{joint}":tuple(JOINTS.index(f"{side}_{p}") for p in parts)
    for side in ("left","right") for joint,parts in (
        ("knee",("hip","knee","ankle")),("hip",("shoulder","hip","knee")))}


def evaluate(result,reference,hidden):
    assert_aligned(result.source,reference)
    if reference.metadata["source_type"] not in {"ground_truth","synthetic_annotation"}:
        raise ValueError("Prediction sources are not independent ground-truth annotations")
    hidden=np.asarray(hidden)
    if hidden.dtype!=np.bool_ or hidden.shape!=reference.observed.shape:
        raise ValueError("Explicit [T,8] evaluation mask required")
    if np.any(hidden & result.source.observed):
        raise ValueError("Evaluation mask includes observations that were not concealed")
    eligible=hidden & reference.observed
    scored=eligible & result.available
    errors=np.linalg.norm(result.xy[scored]-reference.xy[scored],axis=-1)
    mean=float(errors.mean()) if len(errors) else None
    row=dict(joint_eligible=int(eligible.sum()),joint_recovered=int(scored.sum()),
             joint_recovery_coverage=float(scored.sum()/eligible.sum()) if eligible.any() else None,
             joint_position_error_px=mean,
             joint_position_error_diagonal=mean/math.hypot(reference.metadata["width"],reference.metadata["height"]) if mean is not None else None)
    for name,indices in ANGLE_JOINTS.items():
        selected=np.array(indices)
        relevant=hidden[:,selected].any(axis=-1) & reference.observed[:,selected].all(axis=-1)
        count=0
        differences=[]
        for frame in np.flatnonzero(relevant):
            target=angle_deg(*reference.xy[frame,selected])
            if not math.isfinite(target):
                continue
            count+=1
            if result.available[frame,selected].all():
                predicted=angle_deg(*result.xy[frame,selected])
                if math.isfinite(predicted):
                    differences.append(abs(predicted-target))
        row[name+"_eligible"]=count
        row[name+"_recovered"]=len(differences)
        row[name+"_coverage"]=len(differences)/count if count else None
        row[name+"_mae_deg"]=float(np.mean(differences)) if differences else None
    return row


def aggregate(rows):
    """Micro-average conditional errors with counts; retain failures as coverage."""
    output=dict(cases=len(rows))
    for prefix,error_field in [("joint","joint_position_error_px"),
                                *[(name,name+"_mae_deg") for name in ANGLE_JOINTS]]:
        total=sum(r[prefix+"_eligible"] for r in rows)
        recovered=sum(r[prefix+"_recovered"] for r in rows)
        output[prefix+"_eligible"]=total
        output[prefix+"_recovered"]=recovered
        output[prefix+"_coverage"]=recovered/total if total else None
        output[error_field]=sum(r[error_field]*r[prefix+"_recovered"] for r in rows if r[error_field] is not None)/recovered if recovered else None
    return output


def evaluate_events(predicted_events,reference_events=None,*,scorer=None):
    """Future plug-in seam; do not substitute detector events for manual truth."""
    if reference_events is None:
        return {"status":"not_evaluated","reason":"No independent annotated event/boundary reference"}
    if scorer is None:
        raise NotImplementedError("Provide a scorer with explicit event definitions and matching tolerance")
    return scorer(predicted_events,reference_events)
