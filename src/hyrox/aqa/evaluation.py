"""Evaluate frozen candidate flags only after independent human review is supplied."""
import math

DIMENSIONS = ('rhythm', 'motion_range', 'trunk_control', 'coordination')
REVIEW_FIELDS = ('video_id','run_id','rep_id','dimension','label','reviewer','notes')


def blank_reviews(result):
    # No predicted status, number or suggestion is included in this blind label sheet.
    return [dict(video_id=result['video_id'],run_id=result['run_id'],rep_id=r['rep_id'],dimension=d,
                 label='',reviewer='',notes='') for r in result['records'] for d in DIMENSIONS]


def dimension_state(findings, rid, dimension):
    rows=[f for f in findings if f['rep_id']==rid and f['dimension']==dimension]
    if any(f['status']=='review' for f in rows):return 'review'
    if rows and all(f['status']=='within_reference_band' for f in rows):return 'within_reference_band'
    if rows and all(f['status']=='reference' for f in rows):return 'reference'
    return 'unverified'


def evaluate(result, reviews):
    """Present=independently review-worthy deviation, not competition invalidity.

    Abstentions are reported separately. Recall over all labeled positives counts
    abstained positives as missed; conditional recall is also explicitly named.
    No thresholds/model selection are performed by this function.
    """
    ids={r['rep_id'] for r in result['records']}
    seen=set(); labeled=[]
    for row in reviews:
        try:rid=int(row['rep_id'])
        except (ValueError,TypeError):raise ValueError('Invalid reviewed Rep ID')
        if (row['video_id'],row['run_id'])!=(result['video_id'],result['run_id']) or rid not in ids or row['dimension'] not in DIMENSIONS:
            raise ValueError('Review identity/dimension mismatch')
        key=rid,row['dimension']
        if key in seen:raise ValueError('Duplicate review: adjudicate multiple raters first')
        seen.add(key)
        if row['label'] not in ('','present','absent','uncertain'):raise ValueError('Invalid review label')
        if row['label'] and not row['reviewer'].strip():raise ValueError('Attributed review required')
        if row['label'] in ('present','absent') and rid not in result['reference_rep_ids']:
            labeled.append((rid,row['dimension'],row['label']=='present'))
    outputs=[]
    for method,findings in result['ablations'].items():
        dimensions=('rhythm',) if method=='duration_only' else DIMENSIONS
        for dimension in dimensions:
            samples=[r for r in labeled if r[1]==dimension]
            tp=fp=tn=fn=abstain=positive_abstain=0
            for rid,d,truth in samples:
                state=dimension_state(findings,rid,d)
                if state not in ('review','within_reference_band'):
                    abstain+=1;positive_abstain+=int(truth);continue
                pred=state=='review'
                tp+=int(pred and truth);fp+=int(pred and not truth)
                tn+=int(not pred and not truth);fn+=int(not pred and truth)
            ratio=lambda a,b: a/b if b else None
            outputs.append(dict(method=method,dimension=dimension,n_labeled=len(samples),tp=tp,fp=fp,tn=tn,fn=fn,
                abstained=abstain,precision=ratio(tp,tp+fp),recall_all_positives=ratio(tp,tp+fn+positive_abstain),
                recall_decided_only=ratio(tp,tp+fn),f1_all_positives=ratio(2*tp,2*tp+fp+fn+positive_abstain),
                decision_coverage=ratio(len(samples)-abstain,len(samples))))
    return dict(status='evaluated' if labeled else 'awaiting_independent_labels',metrics=outputs,
                target='human-reviewed issue candidates, not overall quality or clinical outcomes')
