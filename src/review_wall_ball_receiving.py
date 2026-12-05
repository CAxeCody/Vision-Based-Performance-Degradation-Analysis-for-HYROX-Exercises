"""Build receiving-phase replays from a saved Wall Ball event comparison."""
import argparse
from datetime import datetime, timezone
from html import escape
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from hyrox.aqa.event_model import FIELDS
from hyrox.aqa.event_review import case_fingerprint, interval_difference, validate_media
from hyrox.exports import write_json
from hyrox.feedback.io import assert_unchanged, load_run, read_json
from hyrox.pose import file_hash
from review_wall_ball_rise import source_clock


RESOLUTION_S = .20  # Existing study reporting resolution, also bounds the gaps between supporting samples.
TITLES = {
    "supported_upright_span": "Upright samples between apparent receipt and the selected bend",
    "receipt_unresolved_upright_span": "Upright with the ball before bending, receipt time unclear",
    "order_unresolved": "Overlap and bending intervals touch or overlap",
    "bent_before_overlap": "Model bend marker before apparent ball–hand overlap",
    "two_markers_only": "Ordered image markers with insufficient evidence of a hold",
    "unresolved": "Receiving sequence unclear",
    "detection_error": "Detection error",
}


def _supported_run(frames, states, pts):
    best, current = [], []
    def span(samples):
        return float(pts[samples[-1]] - pts[samples[0]]) if samples else 0.
    for f in frames:
        state = states[str(f)]
        if state["body_position"] != "upright" or state["ball_relation"] != "apparent_contact":
            current = []
            continue
        if current and pts[f] - pts[current[-1]] > RESOLUTION_S + 1e-8:
            current = []
        current.append(f)
        if span(current) > span(best):
            best = current.copy()
    if len(best) < 2 or span(best) + 1e-8 < RESOLUTION_S:
        return None
    return dict(clip_frames=best, source_time_interval_s=[float(pts[best[0]]),float(pts[best[-1]])],
                sample_span_s=span(best), max_unsampled_gap_s=float(max(pts[b]-pts[a] for a,b in zip(best,best[1:]))))


def receiving_evidence(case, checked, states, pts):
    """Interpret only target evidence on the original clock. References never supply a missing catch."""
    plan, media = case["plan"], case["media"]
    validate_media(plan,media)
    window = media["windows"]["target"]
    samples = list(media["target_cells"].values())
    if len(pts) < window["end_frame"] or any(not pts[b] > pts[a] for a,b in zip(samples,samples[1:])):
        raise ValueError("Invalid source timestamps for target samples")
    result = dict(case_id=case["case_id"], rep_id=plan["rep_id"], source_group=case["source_group_id"],
        state="unresolved", reason="At least one receiving marker is unavailable.", receipt=None, bend=None,
        marker_difference_s=None, upright_overlap=None, corrective_action=None, continuous_hold_verified=False,
        intervening_bent_clip_frames=[], intervening_separated_clip_frames=[],
        window_s=[float(pts[window["start_frame"]]),float(pts[window["end_frame"]-1])])
    if not checked.get("accepted"):
        return dict(result,reason="The original structural checks withheld this case.")
    if checked.get("estimator_kind")!="single_frame_posture_transitions":
        raise ValueError("Expected the categorical single-frame study protocol")
    target=checked["roles"]["target"]
    if target["view_status"]=="wrong_person":
        return dict(result,state="detection_error",reason="The athlete identity failed the view check.")
    if target["view_status"]!="usable":
        return dict(result,reason="The target view did not support a sequence.")
    for f in samples:
        state=states.get(str(f))
        if not isinstance(state,dict) or set(state)!=set(FIELDS) or any(state[k] not in v for k,v in FIELDS.items()):
            raise ValueError("Missing or malformed frame-state record")
    bottom=plan["target_bottom_frame"]
    def endpoint(name):
        event=target["events"][name]
        if event["status"]!="observed":
            return None
        a,b=event["frame_interval"]
        if a not in samples or b not in samples or a>b:
            raise ValueError("Unaligned target event")
        if b>bottom:
            return None
        return dict(clip_frames=[a,b],source_time_interval_s=[float(pts[a]),float(pts[b])])
    receipt,bend=endpoint("receive"),endpoint("descent")
    result.update(receipt=receipt,bend=bend)
    if bend is None:
        return result
    last=bend["clip_frames"][0]
    first=receipt["clip_frames"][1] if receipt else window["start_frame"]
    after_receipt=[f for f in samples if first<=f<=last]
    separated=[f for f in after_receipt if states[str(f)]["ball_relation"]=="separated"]
    bent=[f for f in after_receipt if states[str(f)]["body_position"]=="bent"]
    result.update(intervening_bent_clip_frames=bent,intervening_separated_clip_frames=separated)
    # Without a receipt, stop at the last bend/flight so previous cycles cannot
    # supply the upright run. Within an identified return, posture breaks a
    # run of upright samples. A separated ball also breaks receipt identity.
    breakers=separated if receipt else sorted(set(separated+bent))
    tail=[f for f in after_receipt if not breakers or f>breakers[-1]]
    supported=_supported_run(tail,states,pts)
    result["upright_overlap"]=supported
    if receipt is None:
        if supported:
            result.update(state="receipt_unresolved_upright_span",
                reason="Repeated upright samples show apparent ball–hand overlap before bending. The approach into the hands is unresolved.")
        return result
    delta=interval_difference(bend["source_time_interval_s"],receipt["source_time_interval_s"])
    result["marker_difference_s"]=delta
    if delta[0]<=1e-8 and delta[1]>=-1e-8:
        return dict(result,state="order_unresolved",reason="The sampled transitions cannot resolve which came first.")
    if delta[1]<0:
        return dict(result,state="bent_before_overlap",reason="The bend marker precedes the apparent overlap marker in these images.")
    if delta[0]+1e-8>=RESOLUTION_S and supported and not separated:
        note="Between apparent receipt and the selected bend, the ball and hands overlap through a run of upright samples."
        if bent:
            noun="sample" if len(bent)==1 else "samples"
            note+=f" The classifier also found {len(bent)} bent {noun} elsewhere in this interval. The full interval may contain other movement."
        return dict(result,state="supported_upright_span",reason=note)
    if separated and supported:
        return dict(result,state="two_markers_only",reason="The ball appears separated again between these markers. The later upright samples cannot be attributed to the same return.")
    return dict(result,state="two_markers_only",reason="The two markers are ordered. Coverage of upright ball–hand overlap is insufficient to interpret the interval.")


def load_comparison(directory):
    """Validate the saved case, model, frame states and source clock before reading either density."""
    directory=Path(directory).resolve()
    comparison=read_json(directory/"comparison.json")
    prepared=Path(comparison["prepared_dir"])
    manifest=read_json(prepared/"prepared.json")
    cases=read_json(prepared/"cases.json")
    digest=file_hash(prepared/"cases.json")
    if manifest["cases_sha256"]!=digest or comparison["cases_sha256"]!=digest:
        raise ValueError("Frozen case manifest changed")
    run=load_run(manifest["analysis_dir"])
    if run["hashes"]!=manifest["input_sha256"] or file_hash(manifest["review_config"])!=manifest["review_config_sha256"]:
        raise ValueError("Original analysis or reviewed view changed")
    pts,_,clock=source_clock(manifest,cases,run)
    sm=cases[0].get("source_map")
    source=Path(sm["source_file"] if sm else manifest["video"])
    expected_sha=sm["source_sha256"] if sm else manifest["source_sha256"]
    if file_hash(source)!=expected_sha:
        raise ValueError("Original recording changed")
    by_key={(c["case_id"],c["media"]["density"]):c for c in cases}
    if len(by_key)!=len(cases):raise ValueError("Duplicate target/density")
    rows=[]
    method_digest=None
    for d in ("sparse","dense"):
        arm="events_"+d
        archive=directory/arm
        protocol=read_json(archive/"protocol.json")
        core={k:protocol[k] for k in ("system","schema","model_digest","options")}
        if hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()!=protocol["protocol_sha256"]:
            raise ValueError("Frame-state protocol identity mismatch")
        if method_digest is not None and protocol["protocol_sha256"]!=method_digest:
            raise ValueError("Densities used different visual classifiers")
        method_digest=protocol["protocol_sha256"]
        records=comparison["results"].get(arm)
        if records is None:raise ValueError("Both saved event densities are required")
        used=set()
        for i,record in enumerate(records,1):
            cid=record["case_id"];case=by_key[cid,d];item=archive/f"{i:03d}"
            if (cid in used or case_fingerprint(case)!=record["case_fingerprint"] or read_json(item/"outcome.json")!=record
                    or case_fingerprint(read_json(item/"case.json"))!=record["case_fingerprint"]
                    or case["source_group_id"]!=comparison["source_group_id"] or case["split"]!=comparison["split"]):
                raise ValueError("Model record belongs to a different case")
            used.add(cid)
            raw=read_json(item/"frame_states.json")
            receipts={r["frame"]:r for r in raw["receipts"]}
            sampled={f for role in ("target","reference") for f in case["media"][role+"_cells"].values()}
            if sampled!=set(receipts) or len(sampled)!=len(raw["receipts"]):
                raise ValueError("Missing or duplicated sampled-frame receipt")
            for f in sampled:
                info=receipts[f]; original=case["media"]["review_frames"][str(f)]
                saved=read_json(info["state_file"])
                expected=saved.get("states",dict.fromkeys(FIELDS,"unclear"))
                if (saved["protocol_sha256"]!=method_digest or saved["image_sha256"]!=original["sha256"]
                        or info["image_sha256"]!=original["sha256"] or saved["status"]!=info["status"]
                        or expected!=raw["states"].get(str(f))):
                    raise ValueError("Per-frame state does not match its image/protocol receipt")
            rows.append(dict(case=case,density=d,checked=record["checked"],states=raw["states"],
                             response=read_json(item/"response.json"),directory=str(directory)))
        if used!={cid for cid,den in by_key if den==d}:
            raise ValueError("One or more original targets are missing")
    if {cid for cid,den in by_key if den=="sparse"}!={cid for cid,den in by_key if den=="dense"}:
        raise ValueError("Sparse and dense methods used different targets")
    assert_unchanged(run)
    return dict(rows=rows,pts=pts,clock=clock,source=source,sha256=expected_sha,dir=directory,prepared=prepared,
                cases_sha256=digest,protocol_sha256=method_digest,split=comparison["split"])


def render(path,notes,source):
    rows=[]
    for row in notes:
        support=row["upright_overlap"]
        parts=[v["source_time_interval_s"] for v in (row["receipt"],row["bend"],support) if v]
        lo,hi=row["window_s"]
        if parts:
            lo=max(lo,min(x[0] for x in parts)-.45)
            hi=min(hi,max(x[1] for x in parts)+.45)
        url=escape(Path(source).resolve().as_uri()+f"#t={lo:.4f},{hi:.4f}",quote=True)
        extra=f' Observed sample span {support["sample_span_s"]:.2f} s, largest unseen gap {support["max_unsampled_gap_s"]:.2f} s.' if support else ""
        rows.append(f'<tr><td>{row["rep_id"]}</td><td>{escape(row["density"])}</td><td><strong>{escape(TITLES[row["state"]])}</strong><br>'
                    f'{escape(row["reason"]+extra)}</td><td><a href="{url}">{lo:.2f}–{hi:.2f} s</a></td></tr>')
    page=('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
          '<title>Wall Ball receiving evidence</title><style>body{max-width:980px;margin:2rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#21303a}'
          'table{width:100%;border-collapse:collapse}td,th{padding:.6rem;text-align:left;vertical-align:top;border-bottom:1px solid #d8dfe2}'
          'td:last-child{white-space:nowrap}a{color:#19577e}</style><h1>Wall Ball receiving evidence</h1>'
          '<p>Follow the returning ball into the hands. Then check when the hips begin lowering. The image model labels ball–hand overlap and body posture in sampled frames. The replay lets you check those labels against the source. Time gaps are measured on the source video. Finding an unnecessary pause requires an independent judgment.</p>'
          '<table><thead><tr><th>Rep</th><th>Sampling</th><th>What the frames support</th><th>Replay</th></tr></thead><tbody>'
          +''.join(rows)+'</tbody></table><p><a href="receiving.json">Frame evidence and timestamps</a></p></html>')
    with Path(path).open("x",encoding="utf8") as f:f.write(page)


def summarize_comparison(comparison_dir,output_root):
    batch=load_comparison(comparison_dir)
    output_root=Path(output_root).resolve()
    if output_root.is_relative_to(batch["prepared"]):
        raise ValueError("Choose an output root outside the frozen review")
    notes=[dict(receiving_evidence(r["case"],r["checked"],r["states"],batch["pts"]),density=r["density"]) for r in batch["rows"]]
    dest=output_root/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]);dest.mkdir(parents=True)
    write_json(dest/"receiving.json",dict(version="wall_ball_receiving_evidence_v1.1",source=str(batch["source"]),source_sha256=batch["sha256"],
        comparison=str(batch["dir"]),comparison_sha256=file_hash(batch["dir"]/"comparison.json"),protocol_sha256=batch["protocol_sha256"],
        cases_sha256=batch["cases_sha256"],implementation_sha256=file_hash(Path(__file__)),timestamp_basis=batch["clock"],
        minimum_span_s=RESOLUTION_S,maximum_unseen_gap_s=RESOLUTION_S,split=batch["split"],notes=notes,expert_accuracy=None))
    render(dest/"index.html",notes,batch["source"])
    return dest


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison-dir",type=Path,required=True)
    ap.add_argument("--output-root",type=Path,default=Path("outputs/wall_ball_receiving_review"))
    args=ap.parse_args()
    print("Receiving replays",summarize_comparison(args.comparison_dir,args.output_root)/"index.html")
