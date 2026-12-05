"""Replay a Wall Ball visual comparison with the optional low-hand evidence check."""
import argparse
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from uuid import uuid4

import numpy as np

from hyrox.aqa.event_model import FIELDS, posture_proxy_details, states_to_response
from hyrox.aqa.event_explanation import reviewed_ascent
from hyrox.aqa.event_review import case_fingerprint, screen_events
from hyrox.aqa.wall_ball_hands import low_hands, check_assertion
from hyrox.exports import write_json
from hyrox.feedback.io import assert_unchanged, load_run, read_json
from hyrox.pose import file_hash, load_pose_cache


def target_events(checked):
    if not checked["accepted"]:
        return dict(accepted=False, errors=checked["errors"], brackets={})
    target = checked["roles"]["target"]
    return dict(accepted=True, errors=[], brackets={name:e["frame_interval"] for name,e in target["events"].items()})


def source_clock(case, size):
    spec = case.get("source_map")
    if not spec:
        return None
    media = case["media"]
    if spec["video_sha256"] != media["source_sha256"] or spec["source_group_id"] != case["source_group_id"]:
        raise ValueError("Source map belongs to a different recording")
    path = spec["source_pts_map"]
    if spec.get("source_pts_sha256") and spec["source_pts_sha256"] != file_hash(path):
        raise ValueError("Original presentation time map changed")
    with np.load(path, allow_pickle=False) as data:
        frames, pts = data["source_frames"].copy(), data["source_pts_s"].copy()
    if (len(frames) != size or len(pts) != size or not np.array_equal(frames, np.arange(*spec["source_frame_interval_half_open"]))
            or not np.isfinite(pts).all() or not np.all(np.diff(pts) > 0)):
        raise ValueError("Invalid original frame mapping")
    return frames, pts


def check_case(case, record, stored, protocol_sha, pose, clock, *, include_ascent=False):
    media = case["media"]
    if record["case_id"] != case["case_id"] or record["case_fingerprint"] != case_fingerprint(case):
        raise ValueError("Frame-state result and case identity differ")
    target, reference = (set(media[role+"_cells"].values()) for role in ("target","reference"))
    receipts = {r["frame"]:r for r in stored["receipts"]}
    if (len(receipts) != len(stored["receipts"]) or set(receipts) != target | reference or
            set(stored["states"]) != {str(f) for f in receipts}):
        raise ValueError("Missing or unexpected frame-state receipts")
    updated, changed = {}, []
    for f, receipt in sorted(receipts.items()):
        k = str(f)
        image = media["review_frames"][k]
        evidence = read_json(receipt["state_file"])
        raw = stored["states"][k]
        if (not 0 <= f < len(pose.detected) or receipt["image_sha256"] != image["sha256"]
                or file_hash(image["path"]) != image["sha256"] or evidence["image_sha256"] != image["sha256"]
                or evidence["protocol_sha256"] != protocol_sha or evidence["status"] != receipt["status"]
                or raw != evidence.get("states",dict.fromkeys(FIELDS,"unclear"))):
            raise ValueError("A sampled image or frozen vision state changed")
        updated[k] = raw
        if raw["arm_position"] != "above_head":
            continue
        meta = pose.metadata
        support = low_hands(pose.landmarks[f],meta["landmark_names"],meta["width"],meta["height"],detected=pose.detected[f])
        state = check_assertion(raw["arm_position"], support)
        if state == raw["arm_position"]:
            continue
        updated[k] = dict(raw,arm_position=state)
        changed.append(dict(clip_frame=f,clip_pts_s=media["frame_timestamps_s"][k],
            original_frame=int(clock[0][f]) if clock is not None else None,
            original_pts_s=float(clock[1][f]) if clock is not None else None,
            roles=[name for name, frames in (("target",target),("reference",reference)) if f in frames],
            image=image["path"],image_sha256=image["sha256"],raw_arm=raw["arm_position"],
            reviewed_arm=state,landmark_evidence=support))
    def replay(states):
        return screen_events(case["plan"],states_to_response(case,states),media)
    original = record["checked"]
    raw_result = target_events(replay(stored["states"]))
    if raw_result != target_events(original):
        raise ValueError("Unmodified aggregation does not reproduce the recorded result")
    # Removing an arm assertion must not reauthorize a formerly rejected target/reference sequence.
    revised = original
    if original["accepted"] and changed:
        revised = replay(updated)
        if include_ascent:
            revised = posture_proxy_details(case,updated,revised)
    result = dict(status="reviewed",changed_frames=changed,original=raw_result,reviewed=target_events(revised))
    if include_ascent:
        result["ascent"] = reviewed_ascent(case,original,revised,changed)
    return result


def analyze(directory, method, cache_path=None, *, include_ascent=False):
    directory = Path(directory).resolve()
    cfile = directory/"comparison.json"
    comp = read_json(cfile)
    folder = Path(comp["prepared_dir"])
    meta = read_json(folder/"prepared.json")
    case_file = folder/"cases.json"
    if file_hash(case_file) != meta["cases_sha256"] or meta["cases_sha256"] != comp["cases_sha256"]:
        raise ValueError("Frozen case inputs changed")
    run = load_run(meta["analysis_dir"])
    if run["hashes"] != meta["input_sha256"] or meta["source_sha256"] != run["manifest"]["raw_pose_metadata"]["source_sha256"]:
        raise ValueError("Frozen run and comparison differ")
    review_path = Path(meta["review_config"])
    review = read_json(review_path)
    if (file_hash(review_path) != meta["review_config_sha256"] or review["video_sha256"] != meta["source_sha256"]
            or review["run_id"] != run["manifest"]["run_id"]):
        raise ValueError("View review identity mismatch")
    cache = Path(cache_path or run["manifest"]["raw_cache_path"]).resolve()
    cache_sha = file_hash(cache)
    if cache_sha != run["manifest"]["raw_cache_sha256"]:
        raise ValueError("Expected the exact raw pose cache recorded by this run")
    pose = load_pose_cache(cache)
    if pose.metadata != run["manifest"]["raw_pose_metadata"] or len(pose.detected) != len(run["frames"]):
        raise ValueError("Raw pose metadata or frame alignment changed")
    if method not in ("events_dense","events_sparse") or method not in comp["results"]:
        raise ValueError("The requested comparison has no frozen frame-state results for this arm")
    protocol = read_json(directory/method/"protocol.json")["protocol_sha256"]
    cases = [c for c in read_json(case_file) if c["media"]["density"] == method.split("_")[1]]
    records = comp["results"][method]
    if not cases or len(cases) != len(records) or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Incomplete comparison")
    exclusions = {x["rep_id"]:x["reason"] for x in review.get("exclusions",[])}
    source_map = cases[0].get("source_map")
    clock = source_clock(cases[0],len(pose.detected))
    rows = []
    for i, (case, record) in enumerate(zip(cases, records),1):
        m = case["media"]
        if (case.get("source_map") != source_map or m["source_sha256"] != meta["source_sha256"]
                or case["source_group_id"] != comp["source_group_id"] or record["case_id"] != case["case_id"]):
            raise ValueError("Mixed case, recording or source map")
        roles = {"target":m["rep_id"],"reference":m["reference_rep_id"]}
        excluded = {role:exclusions[rid] for role,rid in roles.items() if rid in exclusions}
        if review.get("view_reviewed") is not True or excluded:
            result = dict(status="withheld_by_source_review",source_exclusions=excluded,changed_frames=[])
        else:
            states = read_json(directory/method/f"{i:03d}"/"frame_states.json")
            result = check_case(case,record,states,protocol,pose,clock,include_ascent=include_ascent)
        rows.append(dict(case_id=case["case_id"],target_rep=roles["target"],reference_rep=roles["reference"],**result))
    assert_unchanged(run)
    return dict(method=method,comparison=str(cfile),comparison_sha256=file_hash(cfile),source_group=comp["source_group_id"],
                cases_sha256=meta["cases_sha256"],raw_pose_cache=str(cache),raw_pose_cache_sha256=cache_sha,
                raw_pose_or_model_rerun=False,shared_boundaries_changed=False,quality_score=None,action=None,cases=rows)


def render(report):
    rows = []
    for c in report["cases"]:
        rows.append(f'<h2>Rep {c["target_rep"]} · reference {c["reference_rep"]}</h2>')
        if c["status"] != "reviewed":
            rows.append(f'<p>Withheld by source review. {escape(str(c["source_exclusions"]))}</p>')
            continue
        if not c["original"]["accepted"]:
            rows.append("<p>The original target/reference sequence failed structural review. Its event estimates remain withheld.</p>")
        first = c["original"]["brackets"].get("arm_rise")
        last = c["reviewed"]["brackets"].get("arm_rise")
        fmt = lambda b: f"{b[0]}–{b[1]}" if b is not None else "unresolved"
        rows.append(f'<p>Target above-head crossing in clip frames. Original {fmt(first)}. After the check {fmt(last)}.</p>')
        if not c["changed_frames"]:
            rows.append("<p>No sampled overhead assertion triggered the low-hand check.</p>")
        for r in c["changed_frames"]:
            t = r["original_pts_s"] if r["original_pts_s"] is not None else r["clip_pts_s"]
            clock = "source" if r["original_pts_s"] is not None else "clip"
            sides = " and ".join(r["landmark_evidence"]["low_sides"]).lower()
            url = escape(Path(r["image"]).resolve().as_uri(),quote=True)
            rows.append(f'<p><a href="{url}">{clock} {t:.3f} s · {", ".join(r["roles"])}</a> — '
                        f'{sides} wrist and hand landmarks fall below the eye line. The overhead assertion was withheld.</p>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Wall Ball hand evidence</title><style>body{max-width:850px;margin:3rem auto;padding:0 1rem;font:17px/1.55 system-ui;color:#263a43}'
            'a{color:#12675e}h2{margin-top:2rem}</style><h1>Wall Ball hand evidence</h1>'
            '<p>Only a clear low-hand observation can withhold a bilateral overhead assertion. All other arm states retain their original uncertainty. '
            'The crossing estimates describe visible postures. Confirm motion onset or technique in the source clip.</p>'
            + "".join(rows) + '<p><a href="review.json">Full frame evidence</a></p></html>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir",required=True,type=Path)
    parser.add_argument("--method",choices=("events_sparse","events_dense"),default="events_dense")
    parser.add_argument("--pose-cache",type=Path,help="Relocated copy of the verified raw cache")
    parser.add_argument("--output-root",type=Path,default=Path("outputs/wall_ball_arm_evidence"))
    args=parser.parse_args()
    root,comp = args.output_root.resolve(),args.comparison_dir.resolve()
    prepared=Path(read_json(comp/"comparison.json")["prepared_dir"]).resolve()
    shared=Path(read_json(prepared/"prepared.json")["analysis_dir"]).resolve()
    if any(root.is_relative_to(p) for p in (comp,prepared,shared)):
        parser.error("Choose an output root outside the frozen inputs")
    report=analyze(comp,args.method,args.pose_cache)
    dest=root/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
    dest.mkdir(parents=True)
    write_json(dest/"review.json",report)
    with (dest/"index.html").open("x",encoding="utf8") as f:
        f.write(render(report))
    print(dest)


if __name__=="__main__":
    main()
