"""Real Penn Action ingestion; shares pose8 adapters, masking and baseline evaluation."""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import uuid
import numpy as np
from scipy.io import loadmat
from ..exports import write_json
from .adapters import from_penn_action_labels
from .data import JOINTS, save_sequence, validate_splits
from .experiment import run_experiment
from .masking import make_plan, PATTERNS
from .preparation import temporal_index

PENN_INDICES = [1,7,9,11,2,8,10,12]  # zero-based; official label names, not verified MediaPipe side equivalence


def read_labels(path):
    d = loadmat(path, squeeze_me=True)
    n = int(d['nframes'])
    for key in ('x','y','visibility'):
        if np.asarray(d[key]).shape != (n,13):
            raise ValueError(f'{path}: invalid {key} shape')
    if not np.isin(d['visibility'],[0,1]).all():
        raise ValueError(f'{path}: nonbinary annotation visibility')
    if int(d['train']) not in {-1,1}:
        raise ValueError(f'{path}: unexpected official split')
    if tuple(np.asarray(d['dimensions']).shape)!=(3,) or int(d['dimensions'][2])!=n:
        raise ValueError(f'{path}: dimensions/nframes mismatch')
    return d


def inventory(root):
    root = Path(root)
    labels = sorted((root/'labels').glob('*.mat'))
    if not labels: raise ValueError('No real Penn Action .mat annotations found')
    issues, records = [], []
    for path in labels:
        try:
            d = read_labels(path)
            n = int(d['nframes'])
            actual = {p.name for p in (root/'frames'/path.stem).glob('*.jpg')}
            if actual != {f'{i:06d}.jpg' for i in range(1,n+1)}:
                issues.append(dict(clip=path.stem,error='missing/extra/nonstandard frame filenames'))
            records.append(dict(clip=path.stem,action=str(d['action']),frames=n,
                official_split='train' if int(d['train'])==1 else 'test',viewpoint=str(d['pose'])))
        except (ValueError, KeyError) as exc:
            issues.append(dict(clip=path.stem,error=str(exc)))
    if {p.name for p in (root/'frames').iterdir() if p.is_dir()}!={p.stem for p in labels}:
        issues.append(dict(error='frame-folder/annotation identities differ'))
    return dict(clips=len(labels),frames=sum(r['frames'] for r in records),
        actions=dict(sorted(Counter(r['action'] for r in records).items())),
        official_splits=dict(Counter(r['official_split'] for r in records)),records=records,issues=issues,
        fps_available=False,subject_ids_available=False,original_recording_ids_available=False)


def sequence_from_labels(path, group):
    d = read_labels(path)
    height,width,_ = map(int,d['dimensions'])
    # Official MATLAB visualizer uses x/y as sub2ind indices: convert 1-based -> 0-based.
    labels = dict(d,x=np.asarray(d['x'],float)-1,y=np.asarray(d['y'],float)-1)
    meta = dict(dataset='Penn_Action',video_id=Path(path).stem,athlete_id=None,
        subject_identity_available=False,split_unit='clip_group',leakage_group=group,
        recording_id=Path(path).stem,original_recording_id=None,recording_id_scope='released_clip_only',
        action=str(d['action']),view_id='released_clip_view',camera_id=None,coarse_viewpoint=str(d['pose']),
        width=width,height=height,fps=1.,timebase='frame_index',fps_known=False,
        timestamp_units='source_frame_index_not_seconds',source_type='ground_truth',is_synthetic=False,
        coordinate_conversion='MATLAB x/y minus one; label row 0 matches 000001.jpg',
        annotation_sha256=sha256(Path(path).read_bytes()).hexdigest(),
        annotation_path=str(Path(path).resolve()),joint_indices=PENN_INDICES,
        label_origin='Penn Action human annotations, visible joints only; not MediaPipe')
    seq = from_penn_action_labels(labels,meta)
    inside = ((seq.xy[...,0]>=0)&(seq.xy[...,0]<width)&(seq.xy[...,1]>=0)&(seq.xy[...,1]<height))
    # Keep original coordinates/visibility; unusable/out-of-image supervision is masked.
    return replace(seq,observed=seq.observed & inside)


def inspect_selected_images(root, records):
    """Decode every selected image and group shared nonblank decoded pixels across clips."""
    import cv2
    parent = {r['clip']:r['clip'] for r in records}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    seen, overlaps, hashes = {}, [], {}
    for record in records:
        clip=record['clip']; d=read_labels(root/'labels'/f'{clip}.mat')
        height,width,_=map(int,d['dimensions']); h=sha256()
        for i in range(1,record['frames']+1):
            path=root/'frames'/clip/f'{i:06d}.jpg'
            image=cv2.imread(str(path))
            if image is None or image.shape[:2]!=(height,width):
                raise ValueError(f'Image decode/dimensions failed: {path}')
            digest=sha256(image.tobytes()).hexdigest();h.update(digest.encode())
            if image[::16,::16].std()<4: continue
            previous=seen.get(digest)
            if previous is not None and previous!=clip:
                a,b=find(previous),find(clip)
                if a!=b:
                    parent[max(a,b)]=min(a,b);overlaps.append([previous,clip])
            else: seen[digest]=clip
        hashes[clip]=h.hexdigest()
    groups={clip:find(clip) for clip in parent}
    return groups,dict(decoded_frames=sum(r['frames'] for r in records),
        exact_shared_frame_group_edges=overlaps,decoded_sequence_sha256=hashes,
        duplicate_check='exact decoded nonblank pixels; recompressed/cropped clips not guaranteed detected')


def split_records(records,groups,seed=5810):
    """Official test held fixed; drop train clips sharing a duplicate group with test."""
    test_groups={groups[r['clip']] for r in records if r['official_split']=='test'}
    train_groups=sorted({groups[r['clip']] for r in records if r['official_split']=='train'}-test_groups)
    if len(train_groups)<2: raise ValueError('Need at least two independent train groups for validation')
    rng=np.random.default_rng(seed)
    val=set(rng.choice(train_groups,max(1,int(np.ceil(.2*len(train_groups)))),replace=False).tolist())
    assigned,excluded={},[]
    for r in records:
        group=groups[r['clip']]
        if r['official_split']=='test': assigned[r['clip']]='test'
        elif group in test_groups: excluded.append(r['clip'])
        else: assigned[r['clip']]='val' if group in val else 'train'
    return assigned,dict(seed=seed,split_unit='clip_group',cross_subject=False,
        counts=dict(Counter(assigned.values())),excluded_train_test_duplicate_clips=excluded,
        residual_risk='Unknown athletes/original sources may overlap; exact duplicates only are controlled')


def make_test_plans(pairs,seed):
    plans,skipped=[],[]
    for seq,_,split in pairs:
        if split!='test': continue
        for length in (5,10,20):
            for pattern in PATTERNS:
                for side in ('left','right'):
                    try: plans.append(make_plan(seq,length,pattern,side,seed))
                    except ValueError as exc:
                        if 'No eligible gap' not in str(exc): raise
                        skipped.append(dict(clip=seq.metadata['video_id'],length=length,pattern=pattern,
                                            side=side,reason='No fully valid visible gap with two valid endpoints'))
    return plans,skipped


def draw_overlays(root,pairs,output,seed):
    import cv2
    rng=np.random.default_rng(seed)
    choices=rng.choice(len(pairs),min(8,len(pairs)),replace=False)
    tiles,details=[],[]
    for index in choices:
        seq,_,split=pairs[index]; clip=seq.metadata['video_id']
        for frame in sorted(rng.choice(len(seq.xy),min(3,len(seq.xy)),replace=False).tolist()):
            image=cv2.imread(str(root/'frames'/clip/f'{frame+1:06d}.jpg'))
            for base,color in [(0,(0,200,255)),(4,(255,220,0))]:
                for j in range(base,base+3):
                    if seq.observed[frame,j:j+2].all():
                        cv2.line(image,tuple(np.rint(seq.xy[frame,j]).astype(int)),
                                 tuple(np.rint(seq.xy[frame,j+1]).astype(int)),color,2)
                for j in range(base,base+4):
                    if seq.observed[frame,j]:
                        point=tuple(np.rint(seq.xy[frame,j]).astype(int))
                        cv2.circle(image,point,4,color,-1)
                        cv2.putText(image,('L' if base==0 else 'R')+JOINTS[j].split('_')[1][:2],point,
                                    cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            text=f'{clip} row={frame} jpg={frame+1} {split}'
            cv2.putText(image,text,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            name=f'{clip}_{frame+1:06d}.png'
            with (output/name).open('xb') as f:f.write(cv2.imencode('.png',image)[1].tobytes())
            # Letterbox without distorting aspect ratio.
            scale=min(320/image.shape[1],240/image.shape[0]);small=cv2.resize(image,None,fx=scale,fy=scale)
            tile=np.zeros((240,320,3),np.uint8);tile[:small.shape[0],:small.shape[1]]=small;tiles.append(tile)
            details.append(dict(clip=clip,row=frame,jpg=frame+1,split=split,file=name))
    while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    with (output/'contact_sheet.png').open('xb') as f:f.write(cv2.imencode('.png',sheet)[1].tobytes())
    write_json(output/'frames.json',details)


def plot_baselines(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .evaluation import aggregate
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    summaries=[]
    for method in ('raw','linear','bounded'):
        values=[aggregate([r for r in rows if r['method']==method and r['gap_frames']==gap]) for gap in (5,10,20)]
        for gap,v in zip((5,10,20),values):summaries.append(dict(method=method,gap_frames=gap,**v))
        axes[0,0].plot([5,10,20],[v['joint_position_error_px'] if v['joint_position_error_px'] is not None else np.nan for v in values],'o-',label=method)
        axes[0,1].plot([5,10,20],[100*(v['joint_coverage'] or 0) for v in values],'o-',label=method)
        for ax,joint in zip(axes[1],('knee','hip')):
            means=[]
            for v in values:
                count=sum(v[f'{s}_{joint}_recovered'] for s in ('left','right'))
                means.append(sum((v[f'{s}_{joint}_mae_deg'] or 0)*v[f'{s}_{joint}_recovered'] for s in ('left','right'))/count if count else np.nan)
            ax.plot([5,10,20],means,'o-',label=method)
    for ax,title in zip(axes.flat,('Joint position error (px)','Recovery coverage (%)','Knee MAE (degrees)','Hip MAE (degrees)')):
        ax.set(title=title,xlabel='Missing frames');ax.set_xticks([5,10,20]);ax.grid(alpha=.25);ax.legend()
    axes[0,1].set_ylim(-5,105)
    fig.suptitle('Real Penn Action squat annotations: held-out clip test\nRaw/bounded errors are N/A when coverage is zero; bounded limit = 4 frames')
    fig.tight_layout()
    with (output/'baseline_comparison.png').open('xb') as stream:fig.savefig(stream,format='png',dpi=150)
    plt.close(fig)
    write_json(output/'summary.json',summaries)


def run(root,output,actions=('squat',),seed=5810):
    import cv2
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    audit=inventory(root);write_json(output/'inventory.json',audit)
    if audit['issues']: raise ValueError('Dataset integrity issues; see inventory.json, stopping before experiments')
    records=[r for r in audit['records'] if r['action'] in actions]
    if not records: raise ValueError('No matching real action labels')
    exclusions=[];accepted=[]
    for r in records:
        d=read_labels(root/'labels'/f'{r["clip"]}.mat')
        first=cv2.imread(str(root/'frames'/r['clip']/'000001.jpg'))
        if first is None or first.shape[:2]!=tuple(d['dimensions'][:2]):
            exclusions.append(dict(clip=r['clip'],reason='First-frame dimensions mismatch or decode failure; no guessed scaling',
                annotated_dimensions=d['dimensions'].tolist(),actual_dimensions=None if first is None else list(first.shape[:2])))
        else:accepted.append(r)
    write_json(output/'data_exclusions.json',exclusions)
    records=accepted
    if not records:raise ValueError('All selected recordings failed dimension preflight')
    print(f'Inventory: {audit["clips"]} clips; selected {len(records)}. Decoding selected frames...',flush=True)
    groups,image_audit=inspect_selected_images(root,records)
    assigned,split_audit=split_records(records,groups,seed)
    write_json(output/'image_audit.json',image_audit);write_json(output/'splits.json',dict(**split_audit,assignment=assigned,groups=groups))
    folder=output/'sequences';folder.mkdir()
    pairs=[];manifest=[];quality=[]
    for r in records:
        clip=r['clip']
        if clip not in assigned:continue
        seq=sequence_from_labels(root/'labels'/f'{clip}.mat',groups[clip])
        save_sequence(folder/f'{clip}.npz',seq)
        pairs.append((seq,seq,assigned[clip]));manifest.append(dict(input=f'sequences/{clip}.npz',target=f'sequences/{clip}.npz',split=assigned[clip]))
        quality.append(dict(clip=clip,frames=len(seq.xy),split=assigned[clip],
            visible_counts=np.sum(seq.visibility>0,axis=0).tolist(),usable_counts=seq.observed.sum(axis=0).tolist(),
            finite_counts=np.isfinite(seq.xy).all(-1).sum(0).tolist()))
    validate_splits([(s,split) for s,_,split in pairs])
    write_json(output/'dataset_manifest.json',dict(schema_version='pose8_pairs.v1',pairs=manifest))
    write_json(output/'quality.json',dict(joints=JOINTS,sequences=quality))
    windows=temporal_index(pairs,length=63,stride=16)
    write_json(output/'temporal_windows.json',dict(schema_version='pose8_windows.v1',windows=windows,length=63,stride=16))
    overlay_dir=output/'overlays';overlay_dir.mkdir();draw_overlays(root,pairs,overlay_dir,seed)
    plans,skipped=make_test_plans(pairs,seed)
    write_json(output/'mask_eligibility.json',dict(eligible_cases=len(plans),skipped_cases=skipped))
    print(f'Splits: {split_audit["counts"]}; baseline masks {len(plans)}, ineligible {len(skipped)}',flush=True)
    baseline=output/'baselines';baseline.mkdir()
    rows=run_experiment(baseline,pairs,seed=seed,fixed_plans=plans,bounded_max_gap_frames=4)
    plot_baselines(rows,baseline)
    from .torch_data import export_tensor_examples
    tensor_report=export_tensor_examples(output/'dataset_manifest.json',output/'temporal_windows.json',output)
    write_json(output/'run.json',dict(actions=list(actions),seed=seed,real_annotations=True,
        selected_clips=len(pairs),selected_frames=sum(len(s.xy) for s,_,_ in pairs),
        split=split_audit,temporal_windows=len(windows),tensor_report=tensor_report,
        baseline_masks=len(plans),training_performed=False,
        fps='unknown; source-frame index only',bounded_gap_frames=4,
        source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
    print(f'Output: {output}',flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/Penn_Action'))
    parser.add_argument('--output-root',type=Path,default=Path('outputs/penn_action'))
    parser.add_argument('--actions',nargs='+',default=['squat'])
    parser.add_argument('--seed',type=int,default=5810)
    args=parser.parse_args()
    name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    run(args.root,args.output_root/name,args.actions,args.seed)
