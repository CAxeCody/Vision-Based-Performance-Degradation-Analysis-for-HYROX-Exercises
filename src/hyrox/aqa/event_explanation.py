"""Describe the two image markers in a Wall Ball ascent on the analyzed video's clock."""
from math import isclose, isfinite

from .event_review import interval_difference, observable_summary


VERSION = "wall_ball_posture_explanation_v1"
MARKERS = {"rise_settled": "Body near upright", "arm_rise": "Hands above the head"}
HAND_REVIEW = "visible_low_hand_against_bilateral_overhead_v1"


def ascent_observation(case, checked):
    """Return a replayable observation from the posture classifier's cited target frames."""
    media, plan = case["media"], case["plan"]
    result = dict(question="rise_arm", status="unverified", interval_s=None, markers={}, replay_s=None,
                  unavailable={}, evidence_frames=[], technical_fault=False, action=None,
                  clock="decoded input-video time", version=VERSION)
    if not checked.get("accepted"):
        reason = "The target and reference did not pass the event checks."
        if checked.get("errors") and all(s.startswith("reference:") for s in checked["errors"]):
            reason = f"Reference Rep {plan['reference_rep_id']} failed the event checks."
        return dict(result, observation=reason)
    if checked.get("estimator_kind") != "single_frame_posture_transitions":
        raise ValueError("The ascent replay requires the single-frame posture classifier")
    target = checked["roles"]["target"]
    if target["view_status"] == "wrong_person":
        return dict(result, status="detection_error", observation="The pose follows another person.")
    if target["view_status"] != "usable" or checked["roles"]["reference"]["view_status"] != "usable":
        return dict(result, observation="The view of the selected athlete or reference is unclear.")

    window = media["windows"]["target"]
    start, end = window["rep_start_frame"], window["rep_end_frame"]
    bottom = plan.get("target_bottom_frame")
    if bottom is not None and not start <= bottom < end:
        raise ValueError("The squat bottom is outside its repetition")
    samples = set(media["target_cells"].values())
    for name, label in MARKERS.items():
        event = target["events"][name]
        if event["status"] != "observed":
            result["unavailable"][name] = event["status"]
            continue
        frames = event["frame_interval"]
        if len(frames) != 2 or not all(type(f) is int and f in samples for f in frames) or frames[0] >= frames[1]:
            raise ValueError("Marker frames must be ordered target samples")
        times = [media["frame_timestamps_s"][str(f)] for f in frames]
        given = event["time_interval_s"]
        if len(given) != 2 or not all(isfinite(t) and isclose(t,u,rel_tol=0,abs_tol=1e-6) for t,u in zip(times,given)) or times[0] >= times[1]:
            raise ValueError("Marker times do not match the target frames")
        if frames[0] < (start if bottom is None else bottom) or frames[1] >= end:
            result["unavailable"][name] = "bracket extends outside the selected ascent"
            continue
        result["markers"][name] = dict(label=label, frames=frames.copy(), time_s=times)

    markers = result["markers"]
    result["evidence_frames"] = sorted({f for m in markers.values() for f in m["frames"]})
    if markers:
        first = min(m["time_s"][0] for m in markers.values())
        last = max(m["time_s"][1] for m in markers.values())
        clock = media["frame_timestamps_s"]
        result["replay_s"] = [max(clock[str(start if bottom is None else bottom)], first - .35),
                              min(clock[str(end - 1)], last + .35)]
    if len(markers) < 2:
        if not markers:
            text = "The samples do not locate either ascent marker within this repetition."
        else:
            key, = markers
            missing = next(k for k in MARKERS if k != key)
            text = (f'The samples locate the transition to "{MARKERS[key].lower()}". '
                    f'The transition to "{MARKERS[missing].lower()}" is unresolved, so their order is unknown.')
            result["status"] = "one_marker"
        return dict(result, observation=text)

    gap = interval_difference(markers["arm_rise"]["time_s"], markers["rise_settled"]["time_s"])
    lo, hi = gap
    if lo > 0 or hi < 0:
        body_first = lo > 0
        early, late = ("body near upright", "hands above the head") if body_first else ("hands above the head", "body near upright")
        low, high = sorted(map(abs, gap))
        text = f'The sampled images place "{early}" before "{late}" by {low:.2f}–{high:.2f} s.'
        status = "body_marker_first" if body_first else "hands_marker_first"
    else:
        text = "The time ranges for body near upright and hands above the head overlap or touch. Their order is unresolved."
        status = "overlapping_brackets"
    return dict(result, observation=text, status=status, interval_s=gap)


def reviewed_ascent(case, original, revised, changed):
    """Describe the same target after the registered raw-pose check on its sampled images."""
    raw = ascent_observation(case,original)
    usable = original.get("accepted") and all(
        original["roles"][role]["view_status"] == "usable" for role in ("target","reference"))
    if not usable:
        return raw
    current = ascent_observation(case,revised) if revised is not original else dict(raw)
    old_marker = raw["markers"].get("arm_rise")
    new_marker = current["markers"].get("arm_rise")
    old_frames = old_marker["frames"] if old_marker else None
    new_frames = new_marker["frames"] if new_marker else None
    end = case["media"]["windows"]["target"]["rep_end_frame"]
    bottom = case["plan"].get("target_bottom_frame")
    conflicts = [
        dict(frame=x["clip_frame"],time_s=x["clip_pts_s"],original_frame=x["original_frame"],
             original_pts_s=x["original_pts_s"],sides=x["landmark_evidence"]["low_sides"],
             image=x["image"],image_sha256=x["image_sha256"])
        for x in changed if "target" in x["roles"] and bottom is not None and bottom <= x["clip_frame"] < end
    ]
    current["hand_review"] = dict(policy=HAND_REVIEW,original_frames=old_frames,reviewed_frames=new_frames,
        original_time_s=old_marker["time_s"] if old_marker else None,
        reviewed_time_s=new_marker["time_s"] if new_marker else None,
        original_order=raw["status"],reviewed_order=current["status"],
        checked_conflicts=len(changed),reference_only_conflicts=sum(x["roles"]==["reference"] for x in changed),
        target_ascent_conflicts=conflicts)
    return current


def summarize_postures(case, checked):
    # Preserve the registered v3 evaluator and receiving readouts for earlier comparisons.
    summary = observable_summary(checked, case["media"])
    if not summary["observations"]:
        return summary
    ascent = ascent_observation(case, checked)
    lines = []
    for item in summary["observations"]:
        if item["question"] == "rise_arm":
            item = dict(ascent)
            timings = [f'{m["label"]} at {m["time_s"][0]:.2f}–{m["time_s"][1]:.2f} s' for m in ascent["markers"].values()]
            if timings:
                item["observation"] += " " + ". ".join(timings) + "."
        lines.append(item)
    return dict(summary, observations=lines, explanation_version=VERSION,
                next_review="Replay each cited movement in its own phase. The ascent markers time posture changes. The onset of leg and arm movement requires separate evidence.")
