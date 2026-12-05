"""Optional AQA review from frozen shared exports; currently Wall Ball adapter only."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import uuid

from hyrox.exports import write_json, write_table
from hyrox.pose import file_hash
from hyrox.feedback.io import load_run, read_json, read_csv, assert_unchanged
from hyrox.aqa.wall_ball import assess
from hyrox.aqa.evaluation import blank_reviews, evaluate, REVIEW_FIELDS
from hyrox.aqa.report import write_report


def inherited_review(path, source):
    """Reuse an explicitly attributed prior view/exclusion decision, never infer it."""
    path=Path(path)
    evidence=read_json(path/'evidence.json')
    manifest=read_json(path/'feedback_manifest.json')
    if manifest.get('evidence_sha256')!=file_hash(path/'evidence.json') or evidence.get('input_sha256')!=source['hashes']:
        raise ValueError('Prior feedback evidence/source hashes differ')
    if (evidence['video_id'],evidence['run_id'])!=(source['manifest']['video_id'],source['manifest']['run_id']):
        raise ValueError('Prior feedback belongs to another run')
    exclusions={r['rep_id']:r['exclusion_reason'] for r in evidence['repetitions'] if r.get('exclusion_reason')}
    return evidence.get('view_reviewed') is True,exclusions


def run_aqa(analysis_dir, output_root, *, exercise='wall_ball', review_config=None, feedback_run=None,
            reference_ids=None, video=None, reviews=None):
    if exercise!='wall_ball':
        raise ValueError('Only wall_ball AQA is implemented. The comparison engine supports other exercise adapters; it does not supply their rules.')
    if review_config and feedback_run:raise ValueError('Choose one review provenance source')
    source=load_run(analysis_dir)
    reviewed,exclusions=False,{}
    groups=None
    if feedback_run:reviewed,exclusions=inherited_review(feedback_run,source)
    if review_config:
        cfg=read_json(review_config)
        if cfg.get('video_sha256')!=source['manifest']['raw_pose_metadata']['source_sha256'] or cfg.get('run_id')!=source['manifest']['run_id']:
            raise ValueError('Review config belongs to another recording/run')
        if not cfg.get('reviewer','').strip() or type(cfg.get('view_reviewed')) is not bool:
            raise ValueError('Attributed boolean view review is required')
        reviewed=cfg['view_reviewed']
        groups=cfg.get('comparison_groups')
        for row in cfg.get('exclusions',[]):
            rid=row['rep_id']
            if type(rid) is not int or rid in exclusions:raise ValueError('Invalid/duplicate exclusion')
            exclusions[rid]=row['reason']
    result=assess(source,view_reviewed=reviewed,exclusions=exclusions,reference_ids=reference_ids,comparison_groups=groups)
    if video:
        video=Path(video).resolve()
        if file_hash(video)!=result['source_sha256']:raise ValueError('Video does not match frozen pose/rep exports')
    evaluation=evaluate(result,read_csv(reviews) if reviews else [])
    root=Path(output_root).resolve()
    if root.is_relative_to(source['directory']):raise ValueError('Output must be outside frozen input')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output=root/result['video_id']/stamp
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'assessment.json',result)
    write_json(output/'evaluation.json',evaluation)
    write_table(output/'human_review_blank.csv',blank_reviews(result),REVIEW_FIELDS)
    findings=[{**r,'reference_rep_ids':';'.join(map(str,r['reference_rep_ids']))} for r in result['findings']]
    if findings:write_table(output/'findings.csv',findings,tuple(findings[0]))
    metric_rows=[dict(rep_id=r['rep_id'],eligible=r['eligible'],blocked_reasons=';'.join(r['blocked_reasons']),
                     **{k:m['value'] for k,m in r['metrics'].items()}) for r in result['records']]
    if metric_rows:write_table(output/'metrics.csv',metric_rows,tuple(metric_rows[0]))
    write_report(output,result,video)
    assert_unchanged(source)
    code=[Path(__file__),*sorted((Path(__file__).parent/'hyrox/aqa').glob('*.py')),
          *sorted((Path(__file__).parent/'hyrox/feedback').glob('*.py'))]
    write_json(output/'aqa_manifest.json',dict(version=result['version'],source_analysis=str(source['directory']),
        input_sha256=source['hashes'],code_sha256={str(p.relative_to(Path(__file__).parent)):file_hash(p) for p in code},
        review_provenance=str(Path(feedback_run or review_config).resolve()) if feedback_run or review_config else None,
        review_sha256=file_hash(Path(feedback_run)/'evidence.json') if feedback_run else file_hash(review_config) if review_config else None,
        evaluation_labels_sha256=file_hash(reviews) if reviews else None,reference_rep_ids=result['reference_rep_ids'],
        shared_inputs_unchanged=True,mediapipe_run=False,llm_run=False,segmentation_changed=False,
        validity_changed=False,independent_quality_labels_provided=bool(reviews)))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis-dir',required=True,type=Path)
    p.add_argument('--exercise',default='wall_ball')
    p.add_argument('--output-root',type=Path,default=Path('outputs/aqa'))
    g=p.add_mutually_exclusive_group();g.add_argument('--review-config',type=Path);g.add_argument('--feedback-run',type=Path)
    p.add_argument('--reference-reps',type=int,nargs='+',help='Same-run descriptive reference; default first three eligible reps')
    p.add_argument('--video',type=Path,help='Optional hash-matched original for local replay links')
    p.add_argument('--reviews',type=Path,help='Independent, attributed human issue labels for evaluation only')
    a=p.parse_args()
    print(run_aqa(a.analysis_dir,a.output_root,exercise=a.exercise,review_config=a.review_config,
                  feedback_run=a.feedback_run,reference_ids=a.reference_reps,video=a.video,reviews=a.reviews))


if __name__=='__main__':main()
