"""Create human-label templates at manual bottom events, including missed reps.

No labels or train/test split are invented. Pose feature failures remain visible.
"""
import argparse
import csv
from pathlib import Path
from hyrox.pose import load_pose_cache,file_hash
from hyrox.exercises.sandbag_lunge_depth import FEATURES,FEATURE_VERSION,frame_proxies,depth_features
from hyrox.exports import write_table,write_json


def prepare(annotations,cache_dir,output):
    with Path(annotations).open(encoding='utf-8-sig',newline='') as f:
        manual = list(csv.DictReader(f))
    poses = {}
    required = {r['video'] for r in manual}
    for p in sorted(Path(cache_dir).glob('*.npz')):
        pose = load_pose_cache(p)
        name = pose.metadata['source_name']
        if name not in required:continue
        if name in poses:
            raise ValueError('Multiple caches for one video; supply a directory with one selected raw cache per source')
        poses[name] = pose
    if set(poses)!=required:raise ValueError('Missing raw caches for annotated videos')
    proxies = {name:frame_proxies(pose) for name,pose in poses.items()}
    rows,seen = [],set()
    for item in manual:
        pose = poses[item['video']]
        t = float(item['bottom_s'])
        if not 0<=t<len(pose.landmarks)/pose.metadata['fps'] or item['complete'] not in {'yes','no'}:
            raise ValueError('Invalid manual timestamp or completeness')
        frame = min(len(pose.landmarks)-1,int(t*pose.metadata['fps']+.5))
        sha = pose.metadata['source_sha256']
        rid = int(item['manual_rep_id'])
        key = f'{sha[:16]}:manual:{rid}'
        if rid<1 or key in seen:raise ValueError('Duplicate or invalid manual rep identity')
        seen.add(key)
        x,q = depth_features(proxies[item['video']],frame,len(pose.landmarks),pose.metadata['fps'])
        eligible = item['complete']=='yes' and x is not None
        row = dict(sample_id=key,video=item['video'],video_sha256=sha,source_group=sha,subject_id='',split='',
            manual_rep_id=rid,bottom_frame=frame,manual_bottom_s=t,complete=item['complete'],
            feature_version=FEATURE_VERSION,feature_status='usable' if eligible else 'partial_cycle' if item['complete']=='no' else q['reason'],
            feature_side=q['side'],feature_coverage=q['coverage'],
            label='',reviewer='',label_reason='',view_reviewed='',note=item.get('note',''))
        row.update({name:float(x[i]) if x is not None else None for i,name in enumerate(FEATURES)})
        rows.append(row)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    write_table(output/'label_template.csv',rows,tuple(rows[0]))
    write_json(output/'preparation_manifest.json',dict(feature_version=FEATURE_VERSION,
        annotations=dict(path=str(Path(annotations).resolve()),sha256=file_hash(annotations)),
        samples=len(rows),usable_complete_samples=sum(r['feature_status']=='usable' for r in rows),
        quality_labels_available=0,split_policy='Human must group linked source videos/views and assign subjects before training',
        input_caches={n:dict(path=str(p.cache_path.resolve()),sha256=file_hash(p.cache_path),video_sha256=p.metadata['source_sha256']) for n,p in poses.items()},
        feature_source_sha256=file_hash(Path(__file__).parent/'hyrox/exercises/sandbag_lunge_depth.py')))
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,default=Path('outputs/pose_cache'))
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(prepare(args.annotations,args.cache_dir,args.output))
