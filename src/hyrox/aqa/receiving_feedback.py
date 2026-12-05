"""Present reviewed receiving markers in the coach without turning image timing into a fault."""
from pathlib import Path

from hyrox.feedback.io import read_json
from hyrox.pose import file_hash


POLICY = "receiving_frame_evidence_v1"
RECEIVING_PATTERNS = {"normal_return_wait", "extra_reset_after_catch"}


def _pair(plan):
    return tuple(plan[k] for k in ("rep_id", "reference_rep_id", "target_start_frame", "target_end_frame",
                                    "reference_start_frame", "reference_end_frame", "fps"))


def load_receiving_notes(comparison, video_sha, shared, review_config, plans, *, include_ascent=False, pose_cache=None):
    """Bind archived classifications to the current video, review, segmentation and exact rep pairs."""
    from review_wall_ball_receiving import TITLES, load_comparison, receiving_evidence

    directory = Path(comparison).resolve()
    index = read_json(directory / "comparison.json")
    prepared = read_json(Path(index["prepared_dir"]) / "prepared.json")
    if prepared["source_sha256"] != video_sha or file_hash(prepared["video"]) != video_sha:
        raise ValueError("Receiving comparison belongs to a different input video")
    if prepared["input_sha256"] != shared["hashes"]:
        raise ValueError("Receiving comparison belongs to a different segmentation run")
    if prepared["review_config_sha256"] != file_hash(review_config):
        raise ValueError("Receiving comparison uses a different view or identity review")
    batch = load_comparison(directory)
    if include_ascent:
        from review_wall_ball_arm_evidence import analyze
        from .event_explanation import HAND_REVIEW, VERSION, ascent_observation
        hands = analyze(directory, "events_dense", pose_cache, include_ascent=True)
        if hands["cases_sha256"] != batch["cases_sha256"] or hands["comparison_sha256"] != file_hash(directory/"comparison.json"):
            raise ValueError("Arm and receiving evidence came from different comparisons")
        hand_cases = {c["case_id"]:c for c in hands["cases"]}
    selected = {p["rep_id"]: _pair(p) for p in plans}
    notes = {}
    for row in batch["rows"]:
        case, checked = row["case"], row["checked"]
        plan = case["plan"]
        rid = plan["rep_id"]
        if row["density"] != "dense" or rid not in selected:
            continue
        if rid in notes or _pair(plan) != selected[rid]:
            raise ValueError("Receiving target, reference or frame boundaries do not match the coaching plan")
        note = receiving_evidence(case, checked, row["states"], batch["pts"])
        if not checked.get("accepted") and checked.get("errors") and all(
                e.startswith("reference:") for e in checked["errors"]):
            note["reason"] = f"The event order in reference Rep {plan['reference_rep_id']} could not be verified."
        elif checked.get("accepted") and checked["roles"]["reference"]["view_status"] != "usable":
            # A problem with the reference is not a target-athlete detection error.
            if note["state"] != "detection_error":
                note = dict(note, state="unresolved", reason="The reference view could not be verified.",
                            receipt=None, bend=None, upright_overlap=None, marker_difference_s=None)
        clip_intervals = {}
        for key in ("receipt", "bend", "upright_overlap"):
            if note[key]:
                frames = note[key]["clip_frames"]
                clip_intervals[key] = [float(shared["frames"][f]["timestamp_s"]) for f in (frames[0], frames[-1])]
        notes[rid] = dict(note, title=TITLES[note["state"]], reference_rep_id=plan["reference_rep_id"],
                          player_intervals_s=clip_intervals)
        if include_ascent:
            hand = hand_cases[case["case_id"]]
            if hand["target_rep"] != rid or hand["reference_rep"] != plan["reference_rep_id"]:
                raise ValueError("Arm evidence belongs to a different repetition pair")
            if hand["status"] == "reviewed":
                notes[rid]["ascent"] = hand["ascent"]
            else:
                withheld = ascent_observation(case,dict(accepted=False,errors=[]))
                withheld["observation"] = "The source-view review could not verify this target and reference pair."
                notes[rid]["ascent"] = withheld
    if selected and not notes:
        raise ValueError("Receiving comparison has no target in the current coaching plan")
    receipt = dict(comparison=str(directory), comparison_sha256=file_hash(directory / "comparison.json"),
                   protocol_sha256=batch["protocol_sha256"], cases_sha256=batch["cases_sha256"],
                   original_source_sha256=batch["sha256"], original_clock=batch["clock"],
                   attached_rep_ids=sorted(notes), view_review_sha256=prepared["review_config_sha256"])
    if include_ascent:
        receipt["ascent_explanation_version"] = VERSION
        receipt["hand_review"] = dict(policy=HAND_REVIEW,raw_pose_cache_sha256=hands["raw_pose_cache_sha256"],
                                      raw_pose_cache=hands["raw_pose_cache"],method=hands["method"])
    return notes, receipt


def _evidence_text(note):
    intervals = note["player_intervals_s"]
    labels = (("bend", "Body bend"), ("receipt", "apparent ball–hand overlap"),
              ("upright_overlap", "upright samples with the ball at the hands"))
    timings = [f"{label} {intervals[key][0]:.2f}–{intervals[key][1]:.2f} s"
               for key, label in labels if key in intervals]
    parts = [note["reason"]]
    if timings:
        parts.append("In the video player, check " + ", ".join(timings) + ".")
    if note.get("upright_overlap"):
        span = note["upright_overlap"]
        parts.append(f"The sampled span is {span['sample_span_s']:.2f} s with up to "
                     f"{span['max_unsampled_gap_s']:.2f} s between samples.")
    return " ".join(parts)


def present_receiving(plans, outcomes, notes):
    """Keep raw model receipts intact. Numeric times always come from verified, sampled frames."""
    raw = {r["rep_id"]: r for r in outcomes}
    result = []
    for plan in plans:
        rid = plan["rep_id"]
        original, note = raw.get(rid), notes.get(rid)
        if original is None and note is None:
            continue
        item = dict(original) if original is not None else dict(rep_id=rid, status="saved_frame_review")
        prior = item.get("screen", {})
        pattern = prior.get("pattern")
        if prior.get("status") == "detection_error":
            result.append(item)
            continue
        if note is not None:
            item["receiving_evidence"] = {k:v for k,v in note.items() if k != "ascent"}
            if "ascent" in note and note["state"] != "detection_error":
                item["ascent_evidence"] = note["ascent"]
        from_selector = prior.get("accepted") and pattern in RECEIVING_PATTERNS
        ascent_claim = prior.get("accepted") and pattern == "separate_rise_and_arm_motion"
        if note is None and not (from_selector or ascent_claim):
            result.append(item)
            continue
        if from_selector or ascent_claim:
            item["raw_selector_pattern"] = pattern
        if note is not None and note["state"] == "detection_error":
            screen = dict(pattern="detection_error", status="detection_error", title="Detection error",
                          next_check=note["reason"], target_frames=[])
        elif note is not None and prior.get("accepted") and not ascent_claim and pattern not in (
                RECEIVING_PATTERNS | {"cannot_tell", "no_clear_difference"}):
            # Keep an unrelated supported cue and its own reference citations intact.
            item["screen"] = dict(prior, next_check=prior["next_check"] + " Receiving review. " + _evidence_text(note))
            result.append(item)
            continue
        elif note is not None:
            frames = sorted({f for key in ("bend", "receipt", "upright_overlap") if note[key]
                             for f in note[key]["clip_frames"]})
            screen = dict(pattern=note["state"], status="sampled_receiving_evidence", title=note["title"],
                          next_check=_evidence_text(note), target_frames=frames)
            if ascent_claim and "ascent" not in note:
                screen["next_check"] += " Replay the rise to check the timing of the arms. The sparse images leave a pause unverified."
        elif ascent_claim:
            screen = dict(pattern="cannot_tell",status="ascent_sequence_unresolved",target_frames=[],
                          title="Rise and arm timing need a closer look",
                          next_check="Replay the rise from the squat bottom. Follow when the hips rise and the hands start moving upward relative to the shoulders. The sparse images leave a pause unverified.")
        else:
            screen = dict(pattern="cannot_tell", status="receiving_sequence_unresolved", target_frames=[],
                          title="Receiving sequence needs a closer look",
                          next_check="Replay the incoming ball and follow the hips into the squat. "
                                     "These sparse images leave the timing unresolved.")
        item["screen"] = dict(screen, accepted=True, action=None, reference_frames=[], errors=[], raw_prose_displayed=False,
                              advice_source="sparse_ascent_replay_v1" if ascent_claim and note is None else POLICY, source_url=None)
        result.append(item)
    return result
