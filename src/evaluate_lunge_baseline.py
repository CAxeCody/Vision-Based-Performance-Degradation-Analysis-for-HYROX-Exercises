"""Evaluate saved lunge runs against manual CSV annotations; no pose inference.

Run from the repository root. Does not alter the detector, annotations, or runs.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from hyrox.evaluation import match_events, event_metrics
from hyrox.pose import file_hash


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(annotations, run_index, output, tolerance_s=.25):
    annotations, run_index, output = map(Path, (annotations, run_index, output))
    manual = read_csv(annotations)
    index = json.loads(run_index.read_text(encoding="utf-8"))
    videos = [item['video'] for item in index]
    if len(set(videos)) != len(videos) or set(videos) != {r['video'] for r in manual}:
        raise ValueError("Run index must contain exactly one run per annotated video")
    required = {'video', 'manual_rep_id', 'bottom_s', 'complete', 'note'}
    if not manual or set(manual[0]) != required:
        raise ValueError("Unexpected annotation schema")
    keys = set()
    for row in manual:
        key = (row['video'], int(row['manual_rep_id']))
        t = float(row['bottom_s'])
        if key in keys or key[1] < 1 or not math.isfinite(t) or t < 0 or row['complete'] not in {'yes', 'no'}:
            raise ValueError("Invalid annotation identity, time or completeness")
        keys.add(key)
    summary, details, false_positives, sources, sensitivity, all_errors = [], [], [], [], [], []
    datasets = []
    for item in index:
        folder = Path(item['output'])
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        events = json.loads((folder/'events.json').read_text(encoding='utf-8'))
        frames = read_csv(folder/'sandbag_lunge_frames.csv')
        common_reps = read_csv(folder/'repetitions.csv')
        reps = events['boundaries']
        meta = manifest['raw_pose_metadata']
        fps = meta['fps']
        if manifest['exercise'] != 'sandbag_lunge' or meta['source_name'] != item['video']:
            raise ValueError("Run identity mismatch")
        if len(frames) != meta['decoded_frames'] or len(common_reps) != len(reps):
            raise ValueError("Run frame/repetition tables disagree")
        if [int(r['rep_id']) for r in common_reps] != [r['rep_id'] for r in reps]:
            raise ValueError("Run repetition IDs disagree")
        observed = sorted([r for r in manual if r['video']==item['video']], key=lambda r: float(r['bottom_s']))
        if any(float(r['bottom_s']) > (len(frames)-1)/fps+1/fps for r in observed):
            raise ValueError("Annotation time exceeds decoded video")
        complete = [r for r in observed if r['complete']=='yes']
        refs = [float(r['bottom_s']) for r in complete]
        preds = [r['bottom_frame']/fps for r in reps]
        pairs = match_events(refs, preds, tolerance_s)
        lookup = {int(complete[i]['manual_rep_id']): j for i, j in pairs}
        metrics = event_metrics(refs, preds, tolerance_s)
        summary.append(dict(video=item['video'], partial_count=len(observed)-len(complete), **metrics))
        datasets.append((refs, preds))
        all_errors.extend(abs(refs[i]-preds[j]) for i,j in pairs)
        for r in observed:
            t, rid = float(r['bottom_s']), int(r['manual_rep_id'])
            f = min(len(frames)-1, int(math.floor(t*fps+.5)))
            near = frames[f]
            j = lookup.get(rid)
            nearby_exclusions = [e['reason'] for e in events['exclusions']
                                 if abs(e['bottom_frame']/fps-t) <= tolerance_s+1e-12]
            missing = [s for s in ('left','right') if near[f'{s}_knee_smoothed_deg']=='']
            evidence = ('; '.join(nearby_exclusions) if nearby_exclusions else
                        'missing smoothed knee at manual frame: '+','.join(missing) if missing else
                        'no accepted boundary within tolerance; inspect event context')
            status = 'partial_excluded' if r['complete']=='no' else 'matched' if j is not None else 'missed'
            details.append(dict(video=r['video'],manual_rep_id=rid,manual_bottom_s=t,
                complete=r['complete'],status=status,predicted_rep_id=reps[j]['rep_id'] if j is not None else '',
                predicted_bottom_frame=reps[j]['bottom_frame'] if j is not None else '',
                predicted_bottom_s=preds[j] if j is not None else '',
                signed_error_s=preds[j]-t if j is not None else '',
                absolute_error_s=abs(preds[j]-t) if j is not None else '',
                nearest_manual_frame=f,left_knee_smoothed_deg=near['left_knee_smoothed_deg'],
                right_knee_smoothed_deg=near['right_knee_smoothed_deg'],
                bilateral_knee_deg=near['bilateral_knee_deg'],
                diagnostic_evidence='' if status=='matched' else evidence,note=r['note']))
        for j, rep in enumerate(reps):
            if j not in {p for _,p in pairs}:
                false_positives.append(dict(video=item['video'],rep_id=rep['rep_id'],bottom_s=preds[j]))
        video_path = Path('data/sandbag_lunges')/item['video']
        verified_video_hash = file_hash(video_path) if video_path.is_file() else None
        if verified_video_hash is not None and verified_video_hash != meta['source_sha256']:
            raise ValueError("Current video differs from evaluated run")
        sources.append(dict(video=item['video'],run_directory=str(folder),run_id=manifest['run_id'],
            source_video_sha256=meta['source_sha256'],local_video_hash_verified=verified_video_hash is not None,
            fps=fps,frames=meta['decoded_frames'],detector_version=manifest['exercise_parameters']['detector_version'],
            source_sha256=manifest['source_sha256'],input_file_sha256={name:file_hash(folder/name) for name in
                ('manifest.json','events.json','repetitions.csv','sandbag_lunge_frames.csv')}))
    tp = sum(r['true_positive'] for r in summary)
    fp = sum(r['false_positive'] for r in summary)
    fn = sum(r['false_negative'] for r in summary)
    overall = dict(reference_count=tp+fn,predicted_count=tp+fp,true_positive=tp,false_positive=fp,
        false_negative=fn,count_error=fp-fn,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        matched_mae_s=sum(all_errors)/tp if tp else None,matched_max_error_s=max(all_errors) if all_errors else None)
    for tol in (.10,.15,.25,.40):
        stats = [event_metrics(refs,preds,tol) for refs,preds in datasets]
        stp = sum(r['true_positive'] for r in stats)
        sensitivity.append(dict(tolerance_s=tol,true_positive=stp,
            false_positive=overall['predicted_count']-stp,false_negative=overall['reference_count']-stp))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'per_video.csv',summary,list(summary[0]))
    write_csv(output/'event_comparison.csv',details,list(details[0]))
    write_csv(output/'false_positives.csv',false_positives,['video','rep_id','bottom_s'])
    write_csv(output/'tolerance_sensitivity.csv',sensitivity,list(sensitivity[0]))
    record = dict(tolerance_s=tolerance_s,matching='maximum cardinality then minimum total absolute timing error; one-to-one',
        eligibility='manual complete=yes only; all accepted detector reps evaluated; partials not counted as references',
        timing='seconds; signed error = prediction minus manual; MAE only among matched pairs',
        scope='five development clips; approximate user-annotated bottom times; not held-out or full-boundary validation',
        annotation_path=str(annotations),annotation_sha256=file_hash(annotations),
        run_index_path=str(run_index),run_index_sha256=file_hash(run_index),
        evaluator_sha256=file_hash(Path(__file__)),matching_code_sha256=file_hash(Path(__file__).parent/'hyrox/evaluation.py'),
        partial_count=sum(r['partial_count'] for r in summary),overall=overall,sources=sources)
    (output/'evaluation.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines = ['# Lunge baseline: manual event comparison','',
        f'Primary matching tolerance: ±{tolerance_s:.2f} seconds. One-to-one bottom-event matching.',
        'Manual complete cycles only; partial clips remain in the event comparison. No detector changes.',
        '', '| Video | Manual complete | Predicted | Matched | Missed | False positive |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['video']} | {r['reference_count']} | {r['predicted_count']} | {r['true_positive']} | {r['false_negative']} | {r['false_positive']} |")
    lines += ['',f"Total: {tp} matched, {fn} missed, {fp} false positives.",
        f"Precision {overall['precision']:.1%}; recall {overall['recall']:.1%}; F1 {overall['f1']:.1%}.",
        f"Matched-event MAE {overall['matched_mae_s']:.4f} s; maximum {overall['matched_max_error_s']:.4f} s.",
        '', 'These are bottom-event metrics on five development clips, not competition validity,',
        'angle accuracy, segmentation-boundary accuracy, or held-out performance.',
        'Zero observed false positives in this small sample does not establish general precision.',
        'Diagnostic missingness is sampled at the nearest manual-time frame and is evidence,',
        'not a proven physical cause. Manual times are approximate; do not interpret milliseconds as annotation precision.',
        '', 'See event_comparison.csv for all manual events, tolerance_sensitivity.csv for timing sensitivity,',
        'and evaluation.json for input/source hashes.']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--run-index',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tolerance-s',type=float,default=.25)
    args = parser.parse_args()
    record = evaluate(args.annotations,args.run_index,args.output,args.tolerance_s)
    print(json.dumps(record['overall'],indent=2))
