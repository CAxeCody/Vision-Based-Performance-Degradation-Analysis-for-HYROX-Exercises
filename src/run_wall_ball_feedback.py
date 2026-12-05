"""Optional offline feedback pilot from frozen shared outputs; no model/network calls."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import uuid
import shutil
import numpy as np

from hyrox.exports import write_json, write_table
from hyrox.pose import file_hash
from hyrox.feedback import VERSION
from hyrox.feedback.io import load_run, read_json, assert_unchanged
from hyrox.feedback.wall_ball import Config, build_evidence, template_feedback
from hyrox.feedback.protocol import build_requests
from hyrox.feedback.report import write_report, export_media


def run_feedback(analysis_dir, output_root, *, video=None, view_reviewed=False, exclusions_path=None, config=Config(), protocol="grounded_v2"):
    source = load_run(analysis_dir)
    exclusions = {}
    if exclusions_path is not None:
        doc = read_json(exclusions_path)
        if doc.get("video_sha256") != source["manifest"]["raw_pose_metadata"]["source_sha256"] or doc.get("run_id") != source["manifest"]["run_id"]:
            raise ValueError("Exclusions belong to another video or frozen run")
        for item in doc["exclusions"]:
            if type(item["rep_id"]) is not int or item["rep_id"] in exclusions:
                raise ValueError("Invalid/duplicate excluded Rep ID")
            exclusions[item["rep_id"]] = item["reason"]
    evidence, curves = build_evidence(source, view_reviewed=view_reviewed, exclusions=exclusions, config=config)
    feedback = template_feedback(evidence)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
    output = Path(output_root).resolve()/evidence["video_id"]/stamp
    if output.is_relative_to(source["directory"]):
        raise ValueError("Feedback outputs must be outside frozen input directory")
    output.mkdir(parents=True, exist_ok=False)
    media = export_media(video, source, evidence, output) if video is not None else []
    write_json(output/"evidence.json", evidence)
    write_json(output/"template_feedback.json", feedback)
    write_json(output/"media.json", media)
    flat = [{k:v for k,v in r.items() if k not in ("events", "blocked_reasons")} | {
        "blocked_reasons":";".join(r["blocked_reasons"]),
        **{f"{name}_peak_{k}":ev[k] for name,ev in r["events"].items() for k in ("status", "frame", "timestamp_s", "coverage", "reason")}}
        for r in evidence["repetitions"]]
    if flat: write_table(output/"temporal_features.csv", flat, tuple(flat[0]))
    if curves: write_table(output/"temporal_signals.csv", curves, tuple(curves[0]))
    requests = build_requests(evidence, media, protocol=protocol)
    comparison_ids = {r['rep_id'] for r in requests['video_plus_evidence']['repetitions']}
    write_json(output/'template_comparison.json',[r for r in feedback if r['rep_id'] in comparison_ids])
    (output/"requests").mkdir()
    for condition, request in requests.items():
        write_json(output/"requests"/(condition+".json"), request)
    fields = ("video_id", "run_id", "rep_id", "start_frame", "end_frame", "bottom_frame",
              "target_identity_ok", "visible_pause", "wrist_motion_visible", "reviewer", "notes")
    reviews = [dict(video_id=evidence["video_id"],run_id=evidence["run_id"],rep_id=r["rep_id"],
                    start_frame=r["start_frame"],end_frame=r["end_frame"],bottom_frame=r["bottom_frame"],
                    target_identity_ok="",visible_pause="",wrist_motion_visible="",reviewer="",notes="") for r in evidence["repetitions"]]
    write_table(output/"factual_review_blank.csv",reviews,fields)
    write_report(output/"report.html",evidence,feedback,media,curves)
    assert_unchanged(source)
    write_json(output/"feedback_manifest.json",dict(version=VERSION,source_analysis=str(source["directory"]),
        input_sha256=source["hashes"],evidence_sha256=file_hash(output/"evidence.json"),
        exclusions_sha256=file_hash(exclusions_path) if exclusions_path else None,
        config=evidence["config"],shared_inputs_unchanged=True,segmentation_changed=False,
        validity_changed=False,raw_pose_cache_read=False,mediapipe_run=False,
        llm_execution="not_run",llm_reason="Provider-neutral requests prepared; no API or local model invoked",
        code_sha256={p.name:file_hash(p) for p in [Path(__file__),*sorted((Path(__file__).parent/'hyrox/feedback').glob('*.py'))]},
        results=dict(candidate_reps=len(flat),timing_eligible=sum(r["timing_eligible"] for r in flat),
                     measured_wrist_knee_pairs=sum(r["wrist_minus_knee_peak_s"] is not None for r in flat)),
        media_relative_to="feedback output root, not requests/"))
    return output


def revise_feedback_run(source_run, output_root, *, focus_phase_review=False):
    """Freeze a V2 request using byte-identical prior evidence and image inputs.

    This is a development regression, not an independent efficacy evaluation.
    No pose extraction, segmentation, re-selection or smoothing is performed.
    """
    source = Path(source_run).resolve()
    root = Path(output_root).resolve()
    if root.is_relative_to(source):
        raise ValueError("Revision must be outside the frozen source run")
    evidence = read_json(source/'evidence.json')
    media = read_json(source/'media.json')
    names = ['evidence.json', 'template_feedback.json', 'template_comparison.json']
    names += [name for name in ('temporal_signals.csv','temporal_features.csv','report.html') if (source/name).is_file()]
    # Validate both frozen legacy requests and all media BEFORE creating new output.
    from hyrox.feedback.protocol import digest
    original = read_json(source/'requests/video_plus_evidence.json')
    if digest({k:v for k,v in original.items() if k!='request_sha256'}) != original['request_sha256'] or digest(evidence) != original['evidence_sha256']:
        raise ValueError("Source request/evidence hash mismatch")
    selected = {m['rep_id'] for m in media} if media else {r['rep_id'] for r in evidence['repetitions']}
    if {r['rep_id'] for r in original['repetitions']} != selected or original['media'] != media:
        raise ValueError("Source media/selection differs from frozen request")
    for item in media:
        for key in ('clip','contact_sheet'):
            path=(source/item[key]).resolve()
            if not path.is_relative_to(source) or not path.is_file() or file_hash(path) != item[key+'_sha256']:
                raise ValueError("Frozen media path or checksum mismatch")
            names.append(item[key])
        # Exporter v1 used exactly this linspace; v2 records it explicitly.
        item.setdefault('sampled_frames', np.linspace(item['start_frame'],item['end_frame']-1,9).astype(int).tolist())
    hashes = {name:file_hash(source/name) for name in names}
    from hyrox.feedback.grounding import PROTOCOL
    output=root/evidence['video_id']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+PROTOCOL.removeprefix('wall_ball_feedback_')+'-'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    for name in names:
        target=output/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/name,target)
        if file_hash(target) != hashes[name]:raise ValueError('Revision copy mismatch')
    write_json(output/'media.json',media)
    (output/'requests').mkdir()
    for condition,request in build_requests(evidence,media,protocol='grounded_v2').items():
        if focus_phase_review:
            from hyrox.feedback.grounding import focused_phase_request
            request=focused_phase_request(request,digest)
        write_json(output/'requests'/f'{condition}.json',request)
    if any(file_hash(source/name)!=checksum for name,checksum in hashes.items()):
        raise ValueError('Source changed during revision')
    write_json(output/'revision.json',dict(protocol=PROTOCOL,source_run=str(source),
        source_request_sha256=original['request_sha256'],source_files_sha256=hashes,
        selected_rep_ids=sorted(selected),same_evidence_and_media=True,
        focused_phase_review=focus_phase_review,
        pose_inference=False,measurements_changed=False,independent_test=False,
        experiment='Known-failure development regression; unchanged model/settings and source images'))
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--analysis-dir",type=Path)
    source.add_argument("--revise-feedback-run",type=Path,help="Reuse byte-identical evidence/media in a separate grounded-v2 run")
    parser.add_argument("--output-root",type=Path,default=Path("outputs/wall_ball_feedback"))
    parser.add_argument("--video",type=Path,help="Optional matching original for three review clips; not uploaded")
    parser.add_argument("--view-reviewed",action="store_true",help="Identity/view manually reviewed; does not correct camera bias")
    parser.add_argument("--exclusions",type=Path,help="Video-hash/run-bound exclusion JSON")
    parser.add_argument("--smooth-s",type=float,default=Config().smooth_s,help="Diagnostic parameter; not a quality threshold")
    parser.add_argument("--protocol",choices=("grounded_v2","legacy_v1"),default="grounded_v2")
    parser.add_argument("--focus-phase-review",action="store_true",help="Smaller phase-comparison task when revising frozen feedback")
    args=parser.parse_args(argv)
    if args.revise_feedback_run:
        if args.video or args.exclusions or args.view_reviewed or args.smooth_s != Config().smooth_s or args.protocol != 'grounded_v2':
            parser.error('Revision reuses frozen evidence; extraction/legacy overrides are not allowed')
        output=revise_feedback_run(args.revise_feedback_run,args.output_root,focus_phase_review=args.focus_phase_review)
    else:
        if args.focus_phase_review:parser.error('--focus-phase-review requires --revise-feedback-run')
        output=run_feedback(args.analysis_dir,args.output_root,video=args.video,view_reviewed=args.view_reviewed,
                            exclusions_path=args.exclusions,config=replace(Config(),smooth_s=args.smooth_s),protocol=args.protocol)
    print(output)
    return output


if __name__=="__main__": main()
