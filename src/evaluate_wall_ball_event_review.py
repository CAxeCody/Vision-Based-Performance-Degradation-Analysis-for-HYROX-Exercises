"""Evaluate saved event predictions without rerunning or retuning the vision model."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from hyrox.aqa.event_review import evaluate_events


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _summary(rows):
    predicted=[r for r in rows if r['predicted']]
    mean=lambda key:sum(r[key] for r in predicted)/len(predicted) if predicted else None
    return dict(n_human_events=len(rows),n_predictions=len(predicted),
        coverage=len(predicted)/len(rows) if rows else None,
        interval_distance_mae_s=mean('interval_distance_s'),midpoint_mae_s=mean('midpoint_error_s'),
        mean_prediction_width_s=mean('prediction_width_s'))


def evaluate_saved(comparison_dirs,annotations):
    """Read frozen case/prediction records; partial human annotation is permitted."""
    if not isinstance(annotations,list):raise ValueError('Annotations must be a list')
    keys=[(a.get('case_id'),a.get('role')) for a in annotations]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate annotations: adjudicate reviewers first')
    loaded=[];known=set();records=[]
    for directory in comparison_dirs:
        directory=Path(directory)
        comparison_path=directory/'comparison.json'
        comparison=json.loads(comparison_path.read_text(encoding='utf8'))
        cases_path=Path(comparison['prepared_dir'])/'cases.json'
        if _hash(cases_path)!=comparison['cases_sha256']:raise ValueError('Frozen cases changed')
        cases=json.loads(cases_path.read_text(encoding='utf8'))
        ids={c['case_id'] for c in cases}
        if known.intersection(ids):raise ValueError('Overlapping comparisons would double count cases')
        known.update(ids)
        loaded.append((comparison,cases,ids))
        records.append(dict(comparison=str(comparison_path),comparison_sha256=_hash(comparison_path),
            cases=str(cases_path),cases_sha256=comparison['cases_sha256']))
    if any(a.get('case_id') not in known for a in annotations):raise ValueError('Unknown annotation case')
    result={}
    for method,density in [('events_sparse','sparse'),('events_dense','dense')]:
        rows=[];excluded=[]
        for comparison,cases,ids in loaded:
            selected=[c for c in cases if c['media']['density']==density]
            subset=[a for a in annotations if a.get('case_id') in ids]
            measured=evaluate_events(selected,comparison['results'][method],subset)
            rows.extend(measured['rows']);excluded.extend(measured['excluded_annotations'])
        by_event={name:_summary([r for r in rows if r['event']==name]) for name in sorted({r['event'] for r in rows})}
        by_source={name:_summary([r for r in rows if r['source_group_id']==name]) for name in sorted({r['source_group_id'] for r in rows})}
        result[method]=dict(_summary(rows),rows=rows,by_event=by_event,by_source=by_source,excluded_annotations=excluded)
    # Matched subset prevents apparent lower error from being explained solely by abstention.
    key=lambda r:(r['case_id'],r['role'],r['event'])
    paired_ids=set.intersection(*[{key(r) for r in result[m]['rows'] if r['predicted']} for m in result])
    paired={m:_summary([r for r in item['rows'] if key(r) in paired_ids]) for m,item in result.items()}
    statuses=Counter(e.get('status') for a in annotations for e in a.get('events',{}).values())
    n=result['events_dense']['n_human_events']
    return dict(status='evaluated_event_timing' if n else 'awaiting_independent_human_event_labels',
        comparisons=records,annotation_records=len(annotations),annotation_status_counts=dict(statuses),
        requested_scope='Only independently observed human target events enter timing denominators.',
        methods=result,matched_prediction_subset=dict(n_event_slots=len(paired_ids),methods=paired),
        model_inference_run=False,quality_accuracy=None,coaching_benefit=None,
        caveats=['State transitions are posture proxies, not verified motion onsets.',
            'Broad overlapping intervals may have zero interval gap despite large midpoint error.',
            'Report abstention, interval width and matched-subset error together.',
            'A few annotated cycles do not establish population accuracy or coaching usefulness.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-dir',action='append',required=True,type=Path)
    parser.add_argument('--annotations',required=True,type=Path)
    parser.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_event_evaluation'))
    args=parser.parse_args()
    annotations=json.loads(args.annotations.read_text(encoding='utf-8-sig'))
    report=evaluate_saved(args.comparison_dir,annotations)
    report.update(annotation_file=str(args.annotations.resolve()),annotation_sha256=_hash(args.annotations),
        evaluated_utc=datetime.now(timezone.utc).isoformat())
    output=args.output_root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    with (output/'evaluation.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(dict(output=str(output),status=report['status'],
        human_events=report['methods']['events_dense']['n_human_events'],model_inference_run=False)))


if __name__=='__main__':main()
