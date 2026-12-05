"""Check a bilateral hands-above-head assertion against visible landmarks in one image."""
import numpy as np

from ..feedback.wall_ball import Config


def low_hands(landmarks, names, width, height, *, detected, min_visibility=None):
    """Return sides with a fully observed hand clearly below the lower eye in image y.

    A positive result challenges the bilateral image assertion. No result offers
    no confirmation of overhead hands, arm-motion onset, release or technique.
    """
    points = np.asarray(landmarks)
    floor = Config().min_visibility if min_visibility is None else min_visibility
    if (points.shape != (len(names), 4) or len(set(names)) != len(names)
            or not np.isfinite([width, height, floor]).all() or width <= 0 or height <= 0 or not 0 <= floor <= 1):
        raise ValueError("Expected finite image dimensions, a visibility floor and named raw pose landmarks")
    result = dict(low_sides=[], sides={}, visibility_floor=floor)
    if not detected:
        return dict(result, reason="no_raw_pose")
    idx = {name:i for i, name in enumerate(names)}
    xy = points[:, :2] * [width, height]
    visible = (np.isfinite(xy).all(axis=1) & np.isfinite(points[:, 3]) & (points[:, 3] >= floor)
               & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    try:
        eyes = [idx[side + "_EYE"] for side in ("LEFT", "RIGHT")]
        shoulders = [idx[side + "_SHOULDER"] for side in ("LEFT", "RIGHT")]
        joints = ("WRIST", "PINKY", "INDEX", "THUMB")
        hands = {side:[idx[side+"_"+joint] for joint in joints] for side in ("LEFT", "RIGHT")}
    except KeyError as exc:
        raise ValueError("An anatomical landmark is absent from the cache schema") from exc
    if not visible[eyes + shoulders].all():
        return dict(result, reason="face_reference_unavailable")
    height_reference = float(xy[shoulders, 1].mean() - xy[eyes, 1].mean())
    if height_reference <= 2:
        return dict(result, reason="vertical_face_reference_unusable")
    lower = float(xy[eyes, 1].max() + max(2., .1 * height_reference))
    result["lower_y_px"] = lower
    for side, indices in hands.items():
        missing = [joint for joint, i in zip(joints, indices) if not visible[i]]
        highest_hand_y = None if missing else float(xy[indices, 1].min())
        result["sides"][side] = dict(unavailable=missing, highest_hand_y_px=highest_hand_y)
        if highest_hand_y is not None and highest_hand_y > lower:
            result["low_sides"].append(side)
    return result


def check_assertion(raw_state, evidence):
    if raw_state not in {"above_head", "front", "low", "unclear"}:
        raise ValueError("Unrecognized visual arm state")
    return "unclear" if raw_state == "above_head" and evidence["low_sides"] else raw_state
