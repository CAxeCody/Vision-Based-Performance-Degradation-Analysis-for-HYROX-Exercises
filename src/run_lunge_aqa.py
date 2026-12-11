"""Descriptive lunge AQA from frozen exports; never reruns or alters segmentation."""
import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
import uuid

from hyrox.aqa.sandbag_lunge import assess
from hyrox.exercises.sandbag_lunge import validate_extras
from hyrox.exports import write_json, write_table
from hyrox.schemas import validate_rows
from hyrox.pose import file_hash, load_pose_cache


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def numeric(row):
    out = dict(row)
    for k,v in row.items():
        if k in ('rep_id','frame_index','start_frame','end_frame','bottom_frame','extension_frame','events_interpolated','left_knee_interpolated','right_knee_interpolated'):
            out[k] = int(v)
        elif k.endswith(('_s','_deg','_fraction')):
            out[k] = float(v) if v else math.nan
    return out


def load_source(directory):
    directory = Path(directory).resolve()
    required = ['manifest.json','repetitions.csv','sandbag_lunge_repetitions.csv','sandbag_lunge_frames.csv']
    if (directory/'lunge_depth_assessment.csv').exists(): required.append('lunge_depth_assessment.csv')
    hashes = {name:file_hash(directory/name) for name in required}
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('exercise')!='sandbag_lunge' or manifest.get('pose_variant')!='raw':
        raise ValueError('Raw Sandbag Lunge exports required')
    meta = manifest['raw_pose_metadata']; fps = meta['fps']; n = meta['decoded_frames']
    if not math.isfinite(fps) or fps <= 0 or type(n) is not int or n < 1 or manifest['video_id']!=meta['source_sha256'][:16]:
        raise ValueError('Invalid video metadata')
    raw_frames = read_csv(directory/'sandbag_lunge_frames.csv')
    raw_extras = read_csv(directory/'sandbag_lunge_repetitions.csv')
    raw_reps = read_csv(directory/'repetitions.csv')
    validate_extras(raw_frames,'frames'); validate_extras(raw_extras,'repetitions')
    validate_rows(raw_reps,'repetitions')
    frames,extras,reps = [[numeric(r) for r in table] for table in (raw_frames,raw_extras,raw_reps)]
    if len(frames)!=n or any(abs(r['timestamp_s']-i/fps)>1e-6 for i,r in enumerate(frames)):
        raise ValueError('Frame count/timing mismatch')
    for table in (frames,extras,reps):
        if any(r.get('run_id')!=manifest['run_id'] or r.get('video_id')!=manifest['video_id'] or r.get('exercise')!='sandbag_lunge' for r in table):
            raise ValueError('Mixed source identities')
    ids = [r['rep_id'] for r in reps]
    if ids!=sorted(set(ids)) or ids!=[r['rep_id'] for r in extras]:
        raise ValueError('One-to-one ordered repetition join required')
    for rep,extra in zip(reps,extras):
        if any(rep[k]!=extra[k] for k in ('start_frame','end_frame')) or extra['end_frame']>n:
            raise ValueError('Boundary join mismatch')
        if abs(rep['duration_s']-(rep['end_frame']-rep['start_frame'])/fps)>1e-6:
            raise ValueError('Duration/boundary mismatch')
        if any(abs(extra[key]-(extra[b]-extra[a])/fps)>1e-6 for key,a,b in (
                ('descent_s','start_frame','bottom_frame'),('ascent_s','bottom_frame','extension_frame'))):
            raise ValueError('Phase timing mismatch')
    depth = read_csv(directory/'lunge_depth_assessment.csv') if 'lunge_depth_assessment.csv' in hashes else []
    if depth:
        if [int(r['rep_id']) for r in depth]!=ids: raise ValueError('Depth join mismatch')
        for row,extra in zip(depth,extras):
            if (row['run_id'],row['video_id'],row['exercise'])!=(manifest['run_id'],manifest['video_id'],'sandbag_lunge') or any(int(row[k])!=extra[k] for k in ('start_frame','end_frame','bottom_frame')):
                raise ValueError('Depth identity/boundary mismatch')
            if row['depth_color'] not in ('green','yellow','red','Unverified'):
                raise ValueError('Invalid depth category')
            if row.get('view_reviewed')!='1': row['depth_color']='Unverified'
    return dict(directory=directory,manifest=manifest,frames=frames,extras=extras,repetitions=reps,depth=depth,hashes=hashes)


def inventory(data_dir, model_dir, annotation_file):
    """Count physical videos by hash and labeled repetitions separately; no inflated frame count."""
    videos = sorted(p for p in Path(data_dir).iterdir() if p.is_file() and p.suffix.lower() in ('.mp4','.mov','.avi','.mkv'))
    data = read_csv(Path(model_dir)/'labeled_dataset.csv')
    annotated = read_csv(annotation_file)
    excluded = read_csv(Path(model_dir)/'excluded_samples.csv')
    excluded_ids = {r['sample_id'] for r in excluded}
    splits = {}
    for row in data:
        if row['sample_id'] in excluded_ids or row['split'] not in ('train','validation','test'): continue
        split = splits.setdefault(row['split'],dict(repetitions=0,labels={}))
        split['repetitions'] += 1
        split['labels'][row['label']] = split['labels'].get(row['label'],0)+1
    return dict(video_files=len(videos),unique_video_hashes=len({file_hash(p) for p in videos}),
        annotation_records=len(annotated),complete_annotation_records=sum(r['complete'].lower()=='yes' for r in annotated),
        feature_snapshot_rows=len(data),excluded_snapshot_rows=len(excluded),depth_model_splits=splits,
        source_sha256={str(p):file_hash(p) for p in (Path(annotation_file),Path(model_dir)/'labeled_dataset.csv',Path(model_dir)/'excluded_samples.csv')},
        note='Snapshot inventory, not independent subjects or AQA training examples. AQA comparisons are rule-based and have no training set.')


def write_report(output,result,*,video=False):
    lines = ['Lunge AQA: '+result['status'],
             f"Accepted cycles: {result['accepted_repetitions']}; eligible for comparison: {result['eligible_repetitions']}"]
    for f in result['findings']:
        if f['status']=='review':
            lines.append(f"Rep {f['rep_id']} ({f['leading_leg']} front): {f['metric']} {f['value']:.3f} {f['unit']}; "
                         f"reference {f['reference_median']:.3f}, change {f['delta']:+.3f}. Review video; this is not a quality failure.")
    for group,metrics in result['group_trends'].items():
        for key,t in metrics.items():
            if t['change'] is not None:
                lines.append(f"{group}: {key}, first/last-three median {t['first_median']:.3f} / {t['last_median']:.3f} {t['unit']}.")
    if result['status']=='insufficient_comparison_evidence':
        lines.append('Insufficient reviewed same-front-leg reference repetitions. No overall score is assigned.')
    lines += result['limitations']
    (output/'feedback.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    body = ''.join('<p>'+escape(line)+'</p>' for line in lines)
    (output/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Lunge AQA</title>'
        '<style>body{max-width:950px;margin:40px auto;font:16px/1.6 Arial;padding:20px}img{width:100%}</style>'
        '<h1>Sandbag Lunge Assessment</h1>'+body+'<img src="quality_trends.png" alt="Observed per-repetition metrics">'
        + ('<video controls style="max-width:100%;max-height:700px" src="annotated.mp4"></video>' if video else '')
        +
        '<p>See assessment.json and findings.csv for source measurements and reference Rep IDs.</p></html>',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,1,figsize=(10,8),sharex=True)
    for ax,key in zip(axes,('ascent_s','duration_s','leading_knee_range_deg')):
        for group in result['comparison_groups']:
            for side,color in [('left','#0072B2'),('right','#D55E00')]:
                records = [r for r in result['records'] if r['rep_id'] in group['rep_ids'] and r['leading_leg']==side]
                good = [r for r in records if r['eligible'] and r['metrics'][key]['stable'] and r['metrics'][key]['value'] is not None]
                ax.scatter([r['rep_id'] for r in good],[r['metrics'][key]['value'] for r in good],color=color,label=group['group_id']+' / '+side)
                bad = [r for r in records if r not in good and r['metrics'][key]['value'] is not None]
                ax.scatter([r['rep_id'] for r in bad],[r['metrics'][key]['value'] for r in bad],color='#999999',marker='x')
        ax.set_ylabel(key);ax.grid(alpha=.2)
    if result['records']: axes[0].legend(fontsize=8)
    axes[-1].set_xlabel('Accepted Rep ID (missed true repetitions are not represented)')
    fig.suptitle('Lunge AQA | descriptive measurements, not a validated quality score\nColored = eligible/stable; gray crosses = excluded or unreviewed')
    fig.tight_layout();fig.savefig(output/'quality_trends.png',dpi=180);plt.close(fig)


def run(analysis_dir,output_root,*,review_config=None,data_dir=None,model_dir=None,annotation_file=None,video=None):
    source = load_source(analysis_dir)
    review = json.loads(Path(review_config).read_text(encoding='utf-8')) if review_config else None
    result = assess(source,review=review)
    pose = None
    if video:
        manifest=source['manifest']
        if file_hash(video)!=result['source_sha256']:raise ValueError('Video/source mismatch')
        if file_hash(manifest['raw_cache_path'])!=manifest['raw_cache_sha256']:raise ValueError('Raw cache hash mismatch')
        pose=load_pose_cache(manifest['raw_cache_path'])
        if (pose.metadata['source_sha256']!=result['source_sha256'] or len(pose.landmarks)!=len(source['frames'])
                or pose.metadata['fps']!=result['fps']):raise ValueError('Cache/source metadata mismatch')
    root = Path(output_root).resolve()
    if root.is_relative_to(source['directory']): raise ValueError('Output must be outside frozen input')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output = root/result['video_id']/stamp;output.mkdir(parents=True,exist_ok=False)
    write_json(output/'assessment.json',result)
    flat = [dict(r,reference_rep_ids=';'.join(map(str,r['reference_rep_ids']))) for r in result['findings']]
    fields = ('rep_id','metric','dimension','unit','value','reference_median','reference_rep_ids','delta','tolerance','status','reason','coverage','stable','evidence_start_frame','evidence_end_frame','comparison_group','leading_leg')
    write_table(output/'findings.csv',flat,fields)
    write_json(output/'review_template.json',dict(video_sha256=result['source_sha256'],run_id=result['run_id'],
        reviewer='',view_reviewed=False,comparison_groups=result['comparison_groups'],exclusions=[]))
    if review: write_json(output/'review_config.json',review)
    write_report(output,result,video=video is not None)
    if video:
        from hyrox.exercises.sandbag_lunge_overlay import render
        rows=[dict(run_id=result['run_id'],video_id=result['video_id'],rep_id=r['rep_id'],
                   start_frame=r['start_frame'],end_frame=r['end_frame'],bottom_frame=r['bottom_frame'],
                   depth_color=r['depth_color'],depth_source=r['depth_source']) for r in result['records']]
        write_table(output/'lunge_depth_assessment.csv',rows,
            ('run_id','video_id','rep_id','start_frame','end_frame','bottom_frame','depth_color','depth_source'))
        render(video,pose,output,aqa=result)
    if all(v is not None for v in (data_dir,model_dir,annotation_file)):
        write_json(output/'dataset_inventory.json',inventory(data_dir,model_dir,annotation_file))
    for name,digest in source['hashes'].items():
        if file_hash(source['directory']/name)!=digest: raise RuntimeError('Frozen source changed')
    write_json(output/'aqa_manifest.json',dict(version=result['version'],source_analysis=str(source['directory']),
        input_sha256=source['hashes'],review_sha256=file_hash(review_config) if review_config else None,
        shared_engine_source='origin/codex/wall-ball-aqa@20a659b254c74f0fcebc9fba115a5be0b38208cc',
        code_sha256={p.name:file_hash(p) for p in [Path(__file__),Path(__file__).parent/'hyrox/aqa/core.py',Path(__file__).parent/'hyrox/aqa/sandbag_lunge.py']},
        mediapipe_run=False,model_trained=False,segmentation_changed=False,shared_inputs_unchanged=True,
        independent_aqa_labels_provided=False,quality_accuracy=None))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis-dir',required=True,type=Path)
    p.add_argument('--output-root',type=Path,default=Path('outputs/lunge_aqa'))
    p.add_argument('--review-config',type=Path,help='Attributed video/run-bound view, groups and exclusions')
    p.add_argument('--video',type=Path,help='Hash-matched original; render shared scoreboard and AQA feedback')
    p.add_argument('--data-dir',type=Path,default=Path('data/sandbag_lunges'))
    p.add_argument('--model-dir',type=Path,default=Path('results/latest_lunge/model'))
    p.add_argument('--annotation-file',type=Path,default=Path('annotations/sandbag_lunge_bottoms.csv'))
    a = p.parse_args()
    print(run(a.analysis_dir,a.output_root,review_config=a.review_config,data_dir=a.data_dir,model_dir=a.model_dir,annotation_file=a.annotation_file,video=a.video))


if __name__=='__main__': main()
