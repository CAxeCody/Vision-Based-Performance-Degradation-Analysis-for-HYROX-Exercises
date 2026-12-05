"""Raw video -> cached pose -> unchanged Wall Ball analysis -> validity -> optional local visual AQA."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import uuid

from hyrox.pose import file_hash
from hyrox.exports import write_json
from hyrox.feedback.io import load_run, read_json, read_csv, assert_unchanged
from hyrox.aqa.coach import VERSION, plans, depth_feedback
from hyrox.aqa.coach_media import export_pairs
from hyrox.aqa.coach_model import run_model
from hyrox.aqa.coach_report import write_report
from hyrox.aqa.receiving_feedback import POLICY, load_receiving_notes, present_receiving
from run_aqa import run_aqa
from run_wall_ball_assessment import main as assessment_main


def resolve_checkpoint(project, explicit=None):
    if explicit:return Path(explicit).resolve()
    pointer=Path(project)/'results/latest_wall_ball/current_depth_model.json'
    if not pointer.is_file():raise ValueError('Depth checkpoint missing; supply --depth-checkpoint or restore the published model')
    data=read_json(pointer);checkpoint=(Path(project)/data['checkpoint']).resolve()
    if not checkpoint.is_relative_to(Path(project).resolve()) or file_hash(checkpoint)!=data['checkpoint_sha256']:
        raise ValueError('Published depth checkpoint identity mismatch')
    return checkpoint


def run_coach(video, output_root, *, project=None, pose_cache=None, cache_dir=None,
              analysis_dir=None, review_config=None, view_reviewed=False, evidence_reviews=None,
              depth_checkpoint=None, ball_run=None, tracking_annotations=None,
              model=None, endpoint='http://127.0.0.1:11434', max_visual_reps=3,
              overlay=False, ffmpeg=None, model_client=None, receiving_comparison=None, event_comparison=None):
    project=Path(project or Path(__file__).resolve().parents[1]).resolve()
    video=Path(video).resolve();source_sha=file_hash(video)
    root=Path(output_root).resolve()
    if analysis_dir and root.is_relative_to(Path(analysis_dir).resolve()):
        raise ValueError('Output must be outside the frozen analysis')
    checkpoint=resolve_checkpoint(project,depth_checkpoint)
    cfg=read_json(review_config) if review_config else None
    if cfg is not None and not analysis_dir:
        raise ValueError('A run-bound review config requires --analysis-dir; never reuse ordinal labels on new segmentation')
    if cfg is not None:
        if type(cfg.get('view_reviewed')) is not bool or not cfg.get('reviewer','').strip():
            raise ValueError('Attributed boolean view review required')
        if cfg.get('video_sha256')!=source_sha:raise ValueError('Review/video mismatch')
        view_reviewed=cfg['view_reviewed']
    frozen=load_run(analysis_dir) if analysis_dir else None
    if frozen and cfg is not None and cfg.get('run_id')!=frozen['manifest']['run_id']:
        raise ValueError('Review/run mismatch')
    if receiving_comparison and event_comparison:
        raise ValueError("Choose a single saved event comparison")
    saved_comparison = event_comparison or receiving_comparison
    if saved_comparison and (not analysis_dir or not review_config):
        raise ValueError('Attach a saved comparison with its original --analysis-dir and --review-config')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output=root/source_sha[:16]/stamp;output.mkdir(parents=True,exist_ok=False)
    cache_dir=Path(cache_dir or project/'outputs/pose_cache').resolve()
    # Existing entry handles cache key/config validation and never overwrites raw cache.
    args=['--video',str(video),'--cache-dir',str(cache_dir),'--output-root',str(output/'analysis'),
          '--depth-checkpoint',str(checkpoint)]
    for name,value in (('--pose-cache',pose_cache),('--analysis-dir',analysis_dir),('--evidence-reviews',evidence_reviews),
                       ('--ball-run',ball_run),('--tracking-annotations',tracking_annotations)):
        if value:args += [name,str(value)]
    if view_reviewed:args.append('--view-reviewed')
    write_json(output/'started.json',dict(version=VERSION,video=str(video),source_sha256=source_sha,
        analysis_args=args,local_model=model,shared_pipeline_changes=False))
    validity_dir=assessment_main(args)
    manifest=read_json(validity_dir/'assessment_manifest.json')
    source=Path(analysis_dir).resolve() if analysis_dir else validity_dir
    shared=load_run(source)
    if not review_config:
        review_config=output/'view_review.json'
        write_json(review_config,dict(video_sha256=source_sha,run_id=shared['manifest']['run_id'],
            view_reviewed=bool(view_reviewed),reviewer='Explicit CLI view-reviewed flag' if view_reviewed else 'No view review supplied',
            exclusions=[]))
    aqa_dir=run_aqa(source,output/'aqa',review_config=review_config,video=video)
    assessment=read_json(aqa_dir/'assessment.json')
    selected=plans(assessment,max_visual_reps)
    receiving_notes, receiving_receipt = {}, None
    if saved_comparison:
        receiving_notes, receiving_receipt = load_receiving_notes(
            saved_comparison, source_sha, shared, review_config, selected, include_ascent=bool(event_comparison),
            pose_cache=manifest['raw_cache_path'])
    write_json(output/'review_plan.json',selected)
    media=export_pairs(video,assessment,selected,output/'media') if selected else []
    write_json(output/'media.json',media)
    outcomes=[];model_status='disabled';model_error=None
    if model and selected:
        try:
            outcomes=run_model(selected,media,output/'model',model=model,endpoint=endpoint,client=model_client)
            model_status='completed' if all(r['status']=='screened' for r in outcomes) else 'completed_with_withheld_responses'
        except (ValueError,OSError,RuntimeError) as exc:
            model_status='failed';model_error=f'{type(exc).__name__}: {exc}'
    elif model:model_status='not_run_no_eligible_comparisons'
    outcomes=present_receiving(selected,outcomes,receiving_notes)
    validity=read_csv(validity_dir/'validity.csv') if (validity_dir/'validity.csv').is_file() else []
    detection_errors={r['rep_id'] for r in assessment['records'] if r['exclusion_reason']}
    detection_errors.update(r['rep_id'] for r in outcomes if r.get('screen',{}).get('status')=='detection_error')
    depth_cards=depth_feedback(validity,assessment,detection_errors)
    annotated=None
    if overlay:
        from hyrox.aqa.coach_video import render
        annotated=render(video,validity_dir,output/'video',detection_errors=detection_errors,ffmpeg=ffmpeg)
    write_json(output/'coaching.json',dict(version=VERSION,plans=selected,outcomes=outcomes,depth_feedback=depth_cards,
        model_status=model_status,model_error=model_error,detection_error_rep_ids=sorted(detection_errors),
        receiving_policy=POLICY,receiving_comparison=receiving_receipt,full_quality_score=None,expert_correctness=None))
    write_report(output,assessment,validity,selected,media,outcomes,video,annotated,depth_cards,
                 model_status=model_status, export_review=True)
    assert_unchanged(shared)
    if frozen:assert_unchanged(frozen)
    if file_hash(Path(manifest['raw_cache_path']))!=manifest['raw_cache_sha256']:
        raise RuntimeError('Raw pose cache changed')
    write_json(output/'manifest.json',dict(version=VERSION,source_video=str(video),source_sha256=source_sha,
        source_analysis=str(source),shared_input_sha256=shared['hashes'],validity_dir=str(validity_dir),
        aqa_dir=str(aqa_dir),raw_cache_path=manifest['raw_cache_path'],raw_cache_sha256=manifest['raw_cache_sha256'],
        depth_checkpoint=str(checkpoint),depth_checkpoint_sha256=file_hash(checkpoint),
        review_config=str(Path(review_config).resolve()),review_config_sha256=file_hash(review_config),
        model_status=model_status,model_error=model_error,visual_review_rep_ids=[p['rep_id'] for p in selected],
        annotated_video=str(annotated) if annotated else None,detection_error_rep_ids=sorted(detection_errors),
        receiving_policy=POLICY,receiving_comparison=receiving_receipt,
        code_sha256={p.name:file_hash(p) for p in [Path(__file__),Path(__file__).parent/'hyrox/aqa/receiving_feedback.py',
            *([Path(__file__).parent/'review_wall_ball_receiving.py'] if saved_comparison else []),
            *([Path(__file__).parent/'hyrox/aqa/event_explanation.py'] if event_comparison else []),
            *([Path(__file__).parent/'review_wall_ball_arm_evidence.py',
               Path(__file__).parent/'hyrox/aqa/wall_ball_hands.py'] if event_comparison else []),
            *sorted((Path(__file__).parent/'hyrox/aqa').glob('coach*.py'))]},
        original_cache_unchanged=True,shared_schema_changed=False,segmentation_changed=False,
        quality_ground_truth_provided=False,model_outputs_are_expert_labels=False))
    print('Coaching report:',output/'report.html',flush=True)
    return output


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',required=True,type=Path)
    p.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_coach'))
    for name in ('pose-cache','cache-dir','analysis-dir','review-config','evidence-reviews','depth-checkpoint','ball-run','tracking-annotations'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--view-reviewed',action='store_true',help='Explicitly confirm consistent target athlete and usable view')
    p.add_argument('--model',help='Optional already installed local vision model; no downloads')
    p.add_argument('--receiving-comparison',type=Path,
                   help='Attach saved dense receiving evidence from the same video, rep run and view review')
    p.add_argument('--event-comparison',type=Path,
                   help='Replay saved receiving and ascent markers from the same video, rep run and view review')
    p.add_argument('--endpoint',default='http://127.0.0.1:11434')
    p.add_argument('--max-visual-reps',type=int,default=3)
    p.add_argument('--overlay',action='store_true',help='Render English scoreboard and raw skeleton, excluding detection errors')
    p.add_argument('--ffmpeg',help='Optional installed encoder for H.264 plus original audio')
    return run_coach(**vars(p.parse_args(argv)))


if __name__=='__main__':main()
