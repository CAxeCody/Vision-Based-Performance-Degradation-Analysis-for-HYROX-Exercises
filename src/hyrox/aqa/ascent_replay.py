"""Select a playback cue for the rise using a reviewed posture or an observed wrist trajectory."""
import numpy as np

from review_wall_ball_rise import measure
from ..feedback.wall_ball import Config, signals_for_side
from .event_explanation import HAND_REVIEW, VERSION


def _reviewed_markers(ascent, record, clock):
    if ascent.get("version") != VERSION or ascent.get("hand_review", {}).get("policy") != HAND_REVIEW:
        return {}, "reviewed_ascent_unavailable"
    if ascent["status"] not in {"one_marker", "body_marker_first", "hands_marker_first", "overlapping_brackets"}:
        return {}, "reviewed_ascent_unresolved"
    markers = {}
    for key, marker in ascent["markers"].items():
        if key not in {"arm_rise", "rise_settled"}:
            raise ValueError("Unknown reviewed ascent marker")
        first, last = marker["frames"]
        if not (type(first) is int and type(last) is int and record["bottom_frame"] <= first < last < record["end_frame"]):
            return {}, "review_frames_outside_target_ascent"
        times = [float(clock[first]), float(clock[last])]
        if len(marker["time_s"]) != 2 or not np.allclose(times, marker["time_s"], rtol=0, atol=.002):
            return {}, "review_clock_mismatch"
        markers[key] = dict(frames=[first, last], time_s=times)
    return markers, "reviewed_ascent_unresolved" if not markers else None


def _wrist_marker(signals, shared, record, clock):
    bounds = [record[key] for key in ("start_frame", "bottom_frame", "extension_frame", "end_frame")]
    start, bottom, _, end = bounds
    extra = shared["rep_extras"][record["rep_id"]]
    if int(extra["events_interpolated"]) or not np.isfinite(signals["knee"][bottom]):
        return {}, "bottom_or_extension_lacks_raw_support"
    # The existing smoothing routine assumes a regular sampling interval.
    if np.any(np.abs(np.diff(clock[start:end]) - 1 / shared["fps"]) > .002):
        return {}, "irregular_rep_clock"
    wrist = measure(signals, shared["fps"], bounds, clock)["events"]["wrist_20"]
    frames = wrist["frame_interval"]
    if frames is None:
        return {}, wrist["reason"]
    if frames[0] < bottom or frames[1] >= end:
        return {}, "wrist_marker_outside_target_ascent"
    return {"wrist_20": dict(frames=frames, time_s=wrist["time_interval_s"])}, None


def _cue(record, source, markers, player, side):
    rep = record["rep_id"]
    for marker in markers.values():
        marker["player_time_s"] = [float(player[f]) for f in marker["frames"]]
    times = [t for marker in markers.values() for t in marker["player_time_s"]]
    first = max(float(player[record["bottom_frame"]]), min(times) - .35)
    last = min(float(player[record["end_frame"] - 1]), max(times) + .35)
    prompt = f"Rep {rep}, {first:.2f}–{last:.2f} s. "
    if source == "observed_pose":
        lo, hi = markers["wrist_20"]["player_time_s"]
        prompt += (f"Watch how far your knees have straightened as your {side} wrist rises "
                   f"relative to your shoulder around {lo:.2f}–{hi:.2f} s.")
    elif "arm_rise" in markers and "rise_settled" in markers:
        prompt += "Compare the height of your hands with how upright you are as you rise."
    elif "arm_rise" in markers:
        prompt += "Replay the rise and follow the height of your hands relative to your head."
    else:
        prompt += "Replay the rise and watch when your torso comes upright."
    return dict(source=source, markers=markers, replay_s=[first, last], suggestion=prompt)


def ascent_replays(shared, assessment, coaching, times, detection_errors, *, player_times=None):
    """Keep one result per preselected pair, in the original coaching-plan order."""
    if (shared["manifest"]["run_id"] != assessment["run_id"]
            or shared["manifest"]["raw_pose_metadata"]["source_sha256"] != assessment["source_sha256"]
            or shared["hashes"] != assessment["input_sha256"]):
        raise ValueError("Ascent cue and shared analysis belong to different runs")
    records = {r["rep_id"]: r for r in assessment["records"]}
    outcomes = {r["rep_id"]: r for r in coaching["outcomes"]}
    tracked = {int(r["rep_id"]): r for r in shared["reps"]}
    clock = np.asarray(times, dtype=float) if times is not None else np.array([])
    clock_ok = (clock.shape == (len(shared["frames"]),) and clock.size >= 2 and np.isfinite(clock).all()
                and np.all(np.diff(clock) > 0))
    # Source-only studies replay the input. The notebook supplies the encoded player's PTS separately.
    player = clock if player_times is None else np.asarray(player_times, dtype=float)
    player_ok = player.shape == (len(shared["frames"]),) and np.isfinite(player).all() and np.all(np.diff(player) > 0)
    side = shared["frames"][0]["selected_side"]
    signals = None
    rows = []
    for plan in coaching["plans"]:
        rid, reference = plan["rep_id"], plan["reference_rep_id"]
        target, ref = records[rid], records[reference]
        for role, r in (("target", target), ("reference", ref)):
            if (plan[role + "_start_frame"], plan[role + "_end_frame"]) != (r["start_frame"], r["end_frame"]):
                raise ValueError("Ascent cue selection and repetition boundaries differ")
        row = dict(rep_id=rid, reference_rep_id=reference, source=None, markers={}, replay_s=None,
                   suggestion=None, reason=None)
        rows.append(row)
        if not assessment["view_reviewed"]:
            row["reason"] = "view_unreviewed"
        elif rid in detection_errors or reference in detection_errors:
            row["reason"] = "detection_error"
        elif (not all(r["eligible"] and not r["exclusion_reason"] and int(tracked[r["rep_id"]]["complete"])
                      for r in (target, ref))
              or target["comparison_group"] != ref["comparison_group"] or target["comparison_group"] is None):
            row["reason"] = "pair_outside_eligible_view"
        elif not clock_ok:
            row["reason"] = "decoded_clock_unavailable"
        elif not player_ok:
            row["reason"] = "player_clock_unavailable"
        else:
            outcome = outcomes.get(rid, {})
            saved = outcome.get("ascent_evidence")
            if saved is not None:
                linked = (outcome.get("receiving_evidence") or {}).get("reference_rep_id")
                if linked is not None and linked != reference:
                    raise ValueError("Saved visual review uses a different reference repetition")
                source = "reviewed_images"
                markers, reason = _reviewed_markers(saved, target, clock)
            else:
                source = "observed_pose"
                if signals is None:
                    signals = signals_for_side(shared, side, Config())
                markers, reason = _wrist_marker(signals, shared, target, clock)
            row["reason"] = reason
            if markers:
                row.update(_cue(target, source, markers, player, side))
    return rows
