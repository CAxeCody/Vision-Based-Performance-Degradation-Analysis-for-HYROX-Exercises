"""Optional event-evidence experiment over frozen Wall Ball exports."""
from pathlib import Path
from datetime import datetime,timezone
import uuid

from ..exports import write_json
from ..pose import file_hash
from ..feedback.io import load_run,read_json,assert_unchanged
from .wall_ball import assess
from .coach import describe,plans as default_plans
from .coach_model import run_model
from .event_media import export_event_media
from .event_review import VERSION,blank_annotation,evaluate_events,case_fingerprint
from .event_model import run_event_model


def explicit_plans(assessment,rep_ids,reference_rep):
    """Selection is explicit and recorded, not hidden tuning of segmentation/thresholds."""
    records={r['rep_id']:r for r in assessment['records']}
    if len(rep_ids)!=len(set(rep_ids)) or reference_rep in rep_ids:
        raise ValueError('Distinct target reps must differ from the reference')
    if any(type(rid) is not int or rid not in records or not records[rid]['eligible'] for rid in [*rep_ids,reference_rep]):
        raise ValueError('Only existing eligible repetitions may be reviewed')
    definitions={d['key']:d for d in assessment['definitions']}
    output=[]
    for rid in rep_ids:
        r,ref=records[rid],records[reference_rep]
        if r['comparison_group']!=ref['comparison_group']:raise ValueError('Reference must share the continuous view group')
        facts=[]
        for name,m in r['metrics'].items():
            other=ref['metrics'][name]
            if m['stable'] and other['stable'] and m['value'] is not None and other['value'] is not None:
                facts.append(dict(id=f'R{rid}:{name}',metric=name,target=m['value'],reference=other['value'],
                    difference=m['value']-other['value'],unit=definitions[name]['unit'],definition=definitions[name]['definition']))
        output.append(dict(rep_id=rid,reference_rep_id=reference_rep,
            category='receiving_and_rise_sequence_review',
            target_start_frame=r['start_frame'],target_end_frame=r['end_frame'],
            reference_start_frame=ref['start_frame'],reference_end_frame=ref['end_frame'],fps=assessment['fps'],
            target_bottom_frame=r['bottom_frame'],reference_bottom_frame=ref['bottom_frame'],
            facts=facts,observation=describe('pre_flexion_s',facts,rid,reference_rep),
            allowed_patterns=['normal_return_wait','extra_reset_after_catch','separate_rise_and_arm_motion',
                'no_clear_difference','cannot_tell','detection_error','boundary_or_clip_effect'],candidate_only=True,
            selection='explicit event audit; v2 selector reused, production candidate selection not evaluated'))
    return output


def prepare_review(analysis_dir,video,output_root,*,review_config,source_group_id,split,
                   rep_ids=None,reference_rep=None,limit=3,source_map=None):
    if split not in ('development','development_teaching','prospective_evaluation'):
        raise ValueError('Explicit source role required')
    if not isinstance(source_group_id,str) or not source_group_id.strip():raise ValueError('Source grouping is required')
    source=load_run(analysis_dir);video=Path(video).resolve();config=read_json(review_config)
    if file_hash(video)!=source['manifest']['raw_pose_metadata']['source_sha256']:raise ValueError('Video/source mismatch')
    if (config.get('video_sha256')!=file_hash(video) or config.get('run_id')!=source['manifest']['run_id']
        or type(config.get('view_reviewed')) is not bool or not isinstance(config.get('reviewer'),str) or not config['reviewer'].strip()):
        raise ValueError('An attributed, run-bound source review is required')
    exclusions={}
    for row in config.get('exclusions',[]):
        if type(row['rep_id']) is not int or row['rep_id'] in exclusions:raise ValueError('Invalid exclusion')
        exclusions[row['rep_id']]=row['reason']
    assessment=assess(source,view_reviewed=config['view_reviewed'],exclusions=exclusions,
        comparison_groups=config.get('comparison_groups'))
    if (rep_ids is None)!=(reference_rep is None):raise ValueError('Explicit targets and reference must be supplied together')
    selected=default_plans(assessment,limit) if rep_ids is None else explicit_plans(assessment,rep_ids,reference_rep)
    records={r['rep_id']:r for r in assessment['records']}
    for plan in selected:
        plan['target_bottom_frame']=records[plan['rep_id']]['bottom_frame']
        plan['reference_bottom_frame']=records[plan['reference_rep_id']]['bottom_frame']
    if not selected:raise ValueError('No eligible event comparisons; inspect source/review rather than changing thresholds')
    metadata=read_json(source_map) if source_map else None
    if metadata and (metadata.get('video_sha256')!=file_hash(video) or metadata.get('source_group_id')!=source_group_id
                     or metadata.get('split')!=split):raise ValueError('Derivative/source-map identity or split mismatch')
    root=Path(output_root).resolve()
    if root.is_relative_to(source['directory']):raise ValueError('Do not write into a frozen analysis')
    out=root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
    write_json(out/'assessment.json',assessment);write_json(out/'plans.json',selected)
    media=export_event_media(video,assessment,selected,out/'media')
    cases=[];annotations=[]
    for plan in selected:
        for density in ('sparse','dense'):
            m=next(m for m in media if m['rep_id']==plan['rep_id'] and m['density']==density)
            case=dict(case_id=f'{source_group_id}:{assessment["source_sha256"][:12]}:R{plan["rep_id"]}',source_group_id=source_group_id,split=split,
                plan=dict(plan,source_sha256=assessment['source_sha256']),media=m,source_map=metadata)
            cases.append(case)
            if density=='dense':
                for role in ('target','reference'):annotations.append(blank_annotation(case['case_id'],source_group_id,m,role))
    write_json(out/'cases.json',cases);write_json(out/'human_annotations_blank.json',annotations)
    write_json(out/'prepared.json',dict(version=VERSION,video=str(video),source_group_id=source_group_id,split=split,
        analysis_dir=str(source['directory']),input_sha256=source['hashes'],source_sha256=assessment['source_sha256'],
        review_config=str(Path(review_config).resolve()),review_config_sha256=file_hash(review_config),
        cases_sha256=file_hash(out/'cases.json'),annotation_template_sha256=file_hash(out/'human_annotations_blank.json'),
        representative_only=True,model_or_quality_labels_used_for_selection=False,segmentation_changed=False,
        code_sha256={p.name:file_hash(p) for p in Path(__file__).parent.glob('event_*.py')}))
    from .event_report import write_annotation_page
    write_annotation_page(out,cases,annotations)
    assert_unchanged(source)
    return out


def execute_review(prepared_dir,*,model='qwen3-vl:4b-instruct',endpoint='http://127.0.0.1:11434',
                   methods=('v2_sparse','events_sparse','events_dense'),annotations=None,client=None):
    root=Path(prepared_dir).resolve();manifest=read_json(root/'prepared.json')
    if file_hash(root/'cases.json')!=manifest['cases_sha256']:raise ValueError('Frozen cases were changed')
    cases=read_json(root/'cases.json')
    if len(set(methods))!=len(methods) or set(methods)-{'v2_sparse','events_sparse','events_dense'}:
        raise ValueError('Unknown or duplicate comparison arm')
    run=load_run(manifest['analysis_dir'])
    if run['hashes']!=manifest['input_sha256']:raise ValueError('Frozen shared inputs changed')
    out=root/'comparisons'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    labels=read_json(annotations) if annotations else read_json(root/'human_annotations_blank.json')
    results={};evaluation={}
    # Fixed explanations are the deterministic baseline; no local-model output is substituted.
    deterministic=[dict(case_id=c['case_id'],observation=c['plan']['observation'],action=None,
        status='measured_description_not_technique_fault') for c in cases if c['media']['density']=='sparse']
    write_json(out/'deterministic.json',deterministic)
    for method in methods:
        density='dense' if method=='events_dense' else 'sparse'
        subset=[c for c in cases if c['media']['density']==density]
        if method=='v2_sparse':
            results[method]=run_model([c['plan'] for c in subset],[c['media'] for c in subset],out/method,
                model=model,endpoint=endpoint,client=client)
        else:
            results[method]=run_event_model(subset,out/method,model=model,endpoint=endpoint,client=client,
                state_bank=root/'frame_state_bank')
            evaluation[method]=evaluate_events(subset,results[method],labels)
    write_json(out/'evaluation.json',evaluation)
    write_json(out/'comparison.json',dict(prepared_dir=str(root),source_group_id=manifest['source_group_id'],
        split=manifest['split'],cases_sha256=manifest['cases_sha256'],methods=list(methods),results=results,
        hypotheses=['More observable context may resolve receiving vs normal airborne waiting.',
          'Denser sampling may reduce event ambiguity; event-sparse vs event-dense isolates density.'],
        expert_quality_accuracy=None,labels_sha256=file_hash(annotations) if annotations else None,
        code_sha256={p.name:file_hash(p) for p in Path(__file__).parent.glob('event_*.py')},
        unchanged_shared_inputs=True,default_pipeline_changed=False))
    from .event_report import write_comparison_page
    write_comparison_page(out,cases,deterministic,results,evaluation)
    assert_unchanged(run)
    return out
