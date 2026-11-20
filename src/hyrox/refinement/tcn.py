"""Independent offline TCN experiment. Never writes production poses or caches."""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import uuid
import numpy as np
import torch
from torch import nn
from ..exports import write_json, write_table
from ..geometry import angle_deg
from .data import JOINTS
from .experiment import load_pairs
from .masking import MaskPlan, apply_mask, joint_indices, PATTERNS, make_plan
from .baselines import recover, derived_pose
from .evaluation import evaluate, aggregate

SWAP = [4,5,6,7,0,1,2,3]


class TemporalRefiner(nn.Module):
    """Five symmetric dilated convolutions: receptive field 1+2*(1+2+4+8+16)=63."""
    def __init__(self,hidden=64):
        super().__init__()
        layers=[]
        for i,d in enumerate((1,2,4,8,16)):
            layers += [nn.Conv1d(40 if i==0 else hidden,hidden,3,padding=d,dilation=d),
                       nn.ReLU(),nn.Dropout(.1)]
        self.temporal=nn.Sequential(*layers)
        self.output=nn.Conv1d(hidden,16,1)

    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(63,8,5):raise ValueError('Expected [B,63,8,5]')
        y=self.output(self.temporal(x.flatten(2).transpose(1,2)))
        return y.transpose(1,2).reshape(-1,63,8,2)


def canonical(sequence):
    """Versioned empirical side correction; raw official-column files stay unchanged."""
    return replace(sequence,xy=sequence.xy[:,SWAP],visibility=sequence.visibility[:,SWAP],
        observed=sequence.observed[:,SWAP],metadata=dict(sequence.metadata,
        side_mapping='penn_anatomical_swap_v1',side_mapping_evidence='18 train/val front-back clips; see mapping audit'))


def map_plan(plan):
    return replace(plan,side='right' if plan.side=='left' else 'left')


def base_coordinates(sequence):
    meta=sequence.metadata
    return (sequence.xy-[meta['width']/2,meta['height']/2])/max(meta['width'],meta['height'])


def fit_normalizer(pairs):
    points=np.concatenate([base_coordinates(s)[s.observed] for s,_,split in pairs if split=='train'])
    mean=points.mean(0);scale=float(np.sqrt(np.mean((points-mean)**2)))
    if not np.isfinite(scale) or scale<1e-6:raise ValueError('Invalid train-only normalization')
    return dict(mean=mean.tolist(),scale=scale,fit_split='train',points=len(points),
                method='image aspect normalization followed by train-only mean and isotropic std')


def windows(sequence,stride=4):
    n=len(sequence.xy)
    if n<=63:return [(0,n)]
    starts=sorted(set(range(0,n-63+1,stride))|{n-63})
    return [(i,i+63) for i in starts]


def pack(sequence,start,stop,hidden,norm,augmentation=None):
    """Only observed coordinates enter x. Target y has a separate valid-label mask."""
    coords=base_coordinates(sequence)[start:stop].copy()
    valid=sequence.observed[start:stop].copy()
    missing=hidden[start:stop].copy()
    vis=sequence.visibility[start:stop].copy()
    if augmentation is not None:
        if augmentation['flip']:
            coords=coords[:,SWAP];coords[...,0]*=-1
            valid,missing,vis=valid[:,SWAP],missing[:,SWAP],vis[:,SWAP]
        coords=coords*augmentation['scale']+augmentation['translation']
    observed=valid & ~missing
    normalized=(coords-norm['mean'])/norm['scale']
    known=observed & np.isfinite(vis)
    x=np.concatenate([np.where(observed[...,None],normalized,0),
        np.where(known,vis,0)[...,None],observed[...,None],known[...,None]],axis=-1)
    y=np.where(valid[...,None],normalized,0)
    size=stop-start
    if not 0<size<=63:raise ValueError('Window must fit 63 frames')
    def padded(a):return np.pad(a,[(0,63-size)]+[(0,0)]*(a.ndim-1))
    return tuple(torch.from_numpy(padded(a).astype(np.float32 if a.dtype!=bool else bool))
                 for a in (x,y,valid & missing,observed))


def context_bounds(sequence,plan):
    n=len(sequence.xy)
    start=max(0,min((plan.start+plan.stop)//2-31,n-63))
    return start,min(n,start+63)


def hidden_loss(prediction,target,hidden,observed):
    error=(prediction-target).square().mean(-1)
    if not hidden.any():raise ValueError('No supervised hidden points in batch')
    return error[hidden].mean()+.05*error[observed].mean() if observed.any() else error[hidden].mean()


def batch_samples(pairs,index,indices,rng,norm,augment=True):
    batch=[]
    for i in indices:
        pair_id,start,stop=index[i];s=pairs[pair_id][0];length=stop-start
        for _ in range(100):
            gap=int(rng.choice([5,10,20]));side=str(rng.choice(['left','right']));pattern=str(rng.choice(list(PATTERNS)))
            if gap+2>length:continue
            first=int(rng.integers(start+1,stop-gap))
            hidden=np.zeros(s.observed.shape,bool);hidden[first:first+gap,joint_indices(side,pattern)]=True
            if (hidden & s.observed).any():break
        else:raise ValueError('Training window has no valid hidden supervision')
        aug=dict(flip=bool(rng.integers(2)),scale=float(rng.uniform(.9,1.1)),
                 translation=rng.uniform(-.04,.04,size=2)) if augment else None
        batch.append(pack(s,start,stop,hidden,norm,aug))
    return tuple(torch.stack([b[k] for b in batch]) for k in range(4))


def validation_cases(pairs):
    cases=[]
    for s,_,split in pairs:
        if split!='val':continue
        for length in (5,10,20):
            for pattern in PATTERNS:
                for side in ('left','right'):
                    try:plan=make_plan(s,length,pattern,side,5810)
                    except ValueError as exc:
                        if 'No eligible gap' not in str(exc):raise
                        continue
                    _,hidden=apply_mask(s,plan);start,stop=context_bounds(s,plan)
                    cases.append((s,plan,hidden,start,stop))
    return cases


@torch.no_grad()
def validate(model,cases,norm):
    model.eval();total=count=0
    for offset in range(0,len(cases),32):
        values=[pack(s,start,stop,h,norm) for s,_,h,start,stop in cases[offset:offset+32]]
        x,y,h,_=(torch.stack([v[k] for v in values]) for k in range(4))
        error=(model(x)-y).square().mean(-1)
        total+=float(error[h].sum());count+=int(h.sum())
    if not count:raise ValueError('No validation supervision')
    return total/count


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def smoke(pairs,index,norm):
    seed_all(7);rng=np.random.default_rng(7);model=TemporalRefiner()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    x,y,h,o=batch_samples(pairs,index,list(range(min(16,len(index)))),rng,norm,False)
    losses=[]
    for _ in range(40):
        model.train();optimizer.zero_grad();pred=model(x)
        loss=hidden_loss(pred,y,h,o);loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('Nonfinite smoke loss or gradients')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
    if np.mean(losses[-5:])>=np.mean(losses[:5]):raise ValueError('Smoke loss did not decrease')
    return dict(steps=40,initial_mean=float(np.mean(losses[:5])),final_mean=float(np.mean(losses[-5:])),
                gradients_finite=True,output_shape=list(pred.shape),losses=losses)


def train_one(pairs,index,norm,cases,seed,output,epochs):
    seed_all(seed);rng=np.random.default_rng(seed);model=TemporalRefiner()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');stale=0;history=[];best_epoch=0;best_state=None
    for epoch in range(1,epochs+1):
        model.train();loss_sum=count=0
        order=rng.permutation(len(index))
        for offset in range(0,len(order),32):
            x,y,h,o=batch_samples(pairs,index,order[offset:offset+32],rng,norm)
            optimizer.zero_grad();loss=hidden_loss(model(x),y,h,o)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();loss_sum+=float(loss.detach())*len(x);count+=len(x)
        val=validate(model,cases,norm)
        history.append(dict(epoch=epoch,train_loss=loss_sum/count,val_hidden_mse=val))
        if val<best-1e-6:
            best=val;best_epoch=epoch;stale=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        print(f'seed={seed} epoch={epoch} train={loss_sum/count:.5f} val={val:.5f}',flush=True)
        if stale>=10:break
    with (output/'best.pt').open('xb') as stream:
        torch.save(dict(state_dict=best_state,normalizer=norm,seed=seed,best_epoch=best_epoch,
                        best_val_hidden_mse=best,architecture='TCN64_RF63'),stream)
    write_json(output/'history.json',history)
    return dict(seed=seed,best_epoch=best_epoch,best_val_hidden_mse=best,epochs_run=len(history),
                checkpoint_sha256=sha256((output/'best.pt').read_bytes()).hexdigest())


def bottom_region(sequence,side):
    ids=[JOINTS.index(f'{side}_{j}') for j in ('hip','knee','ankle')]
    angles=np.full(len(sequence.xy),np.nan)
    for i in np.flatnonzero(sequence.observed[:,ids].all(-1)):
        angles[i]=angle_deg(*sequence.xy[i,ids])
    if np.isfinite(angles).sum()<3:return None
    bottom=int(np.nanargmin(angles))
    if bottom in {0,len(angles)-1}:return None
    region=np.zeros(len(angles),bool);region[max(0,bottom-5):bottom+6]=True
    return region


@torch.no_grad()
def evaluate_frozen(pairs,legacy_plans,norm,checkpoints,output):
    """First test access after every seed's checkpoint is fixed; same 63-frame context."""
    lookup={s.key:s for s,_,split in pairs if split=='test'}
    models={}
    for seed,path in checkpoints.items():
        model=TemporalRefiner();model.load_state_dict(torch.load(path,weights_only=True)['state_dict']);model.eval();models[str(seed)]=model
    rows=[];phase_rows=[];case_records=[]
    for case_id,legacy in enumerate(legacy_plans):
        s=lookup[legacy.sequence_key];plan=map_plan(legacy)
        corrupted,hidden=apply_mask(s,plan);start,stop=context_bounds(s,plan)
        x,_,_,_=pack(s,start,stop,hidden,norm)
        # Linear is explicitly restricted to the identical source-frame window.
        cut=replace(corrupted,xy=corrupted.xy[start:stop],visibility=corrupted.visibility[start:stop],
                    observed=corrupted.observed[start:stop],timestamps=corrupted.timestamps[start:stop])
        linear=recover(cut,'linear');xy=np.where(corrupted.observed[...,None],corrupted.xy,np.nan)
        xy[start:stop]=linear.xy
        results={'linear':derived_pose(corrupted,xy,'linear_same_context','interpolation')}
        for seed,model in models.items():
            pred=model(x[None])[0,:stop-start].numpy()*norm['scale']+norm['mean']
            pred=pred*max(s.metadata['width'],s.metadata['height'])+[s.metadata['width']/2,s.metadata['height']/2]
            filled=np.where(corrupted.observed[...,None],corrupted.xy,np.nan)
            local=filled[start:stop].copy();missing=~corrupted.observed[start:stop]
            local[missing]=pred[missing];filled[start:stop]=local
            results['tcn_'+seed]=derived_pose(corrupted,filled,'tcn_'+seed,'model')
        region=bottom_region(s,plan.side)
        common=dict(case_id=case_id,clip=s.metadata['video_id'],gap_frames=plan.length,
                    pattern=plan.pattern,side=plan.side,start_frame=plan.start,end_frame=plan.stop,
                    context_start=start,context_end=stop)
        for method,result in results.items():
            rows.append(dict(**common,method=method,**evaluate(result,s,hidden)))
            if region is not None:
                for label,mask in [('reference_bottom',region),('other_frames',~region)]:
                    phase_rows.append(dict(**common,method=method,phase=label,**evaluate(result,s,hidden & mask[:,None])))
        case_records.append(dict(**common,legacy_side=legacy.side,bottom_reference_available=region is not None))
    write_table(output/'test_metrics.csv',rows,tuple(rows[0]))
    write_table(output/'phase_metrics.csv',phase_rows,tuple(phase_rows[0]))
    write_json(output/'test_cases.json',case_records)
    summaries=[]
    for method in ['linear',*['tcn_'+str(s) for s in checkpoints]]:
        for gap in (5,10,20):
            selected=[r for r in rows if r['method']==method and r['gap_frames']==gap]
            summaries.append(dict(method=method,gap_frames=gap,**aggregate(selected)))
    write_json(output/'test_summary.json',summaries)
    for name,key,values,data in [('pattern_summary','pattern',PATTERNS,rows),
                                ('phase_summary','phase',['reference_bottom','other_frames'],phase_rows)]:
        summary=[]
        for method in ['linear',*['tcn_'+str(s) for s in checkpoints]]:
            for gap in (5,10,20):
                for value in values:
                    summary.append(dict(method=method,gap_frames=gap,**{key:value},
                        **aggregate([r for r in data if r['method']==method and r['gap_frames']==gap and r[key]==value])))
        write_json(output/(name+'.json'),summary)
    return summaries


def plots(output,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(seeds),figsize=(15,4),squeeze=False)
    for ax,seed in zip(axes[0],seeds):
        history=json.loads((output/f'seed_{seed}'/'history.json').read_text())
        ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='train hidden + .05 observed')
        ax.plot([r['epoch'] for r in history],[r['val_hidden_mse'] for r in history],label='val hidden MSE')
        ax.set(title=f'Seed {seed}',xlabel='Epoch',ylabel='Normalized loss');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'loss_curves.png',dpi=150);plt.close(fig)
    rows=json.loads((output/'test_summary.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,metric in zip(axes,['joint_position_error_px','knee','hip']):
        def value(r):
            if metric=='joint_position_error_px':return r[metric]
            count=sum(r[f'{s}_{metric}_recovered'] for s in ('left','right'))
            return sum((r[f'{s}_{metric}_mae_deg'] or 0)*r[f'{s}_{metric}_recovered'] for s in ('left','right'))/count if count else np.nan
        baseline=[value(r) for r in rows if r['method']=='linear']
        values=np.array([[value(r) for r in rows if r['method']==f'tcn_{seed}'] for seed in seeds])
        ax.plot([5,10,20],baseline,'o-',label='Linear same context')
        ax.errorbar([5,10,20],values.mean(0),yerr=values.std(0),fmt='o-',capsize=4,label='TCN mean +/- seed SD')
        ax.set(xlabel='Missing frames',ylabel=metric,title=metric);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'test_comparison.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('outputs/penn_action/20261029T042338Z-ac17b0d2'))
    parser.add_argument('--output-root',type=Path,default=Path('outputs/tcn'))
    parser.add_argument('--mapping-audit',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args()
    audit=json.loads(args.mapping_audit.read_text())
    if audit.get('decision')!='penn_anatomical_swap_v1' or not audit.get('reviewed'):
        raise ValueError('Reviewed side mapping required before training')
    torch.set_num_threads(4)
    output=args.output_root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    original=load_pairs(args.dataset/'dataset_manifest.json')
    pairs=[(canonical(s),canonical(t),split) for s,t,split in original]
    index=[(i,a,b) for i,(s,_,split) in enumerate(pairs) if split=='train' for a,b in windows(s)
           if s.observed[a:b].any()]
    norm=fit_normalizer(pairs);cases=validation_cases(pairs);seeds=[5810,5811,5812]
    config=dict(seeds=seeds,epochs=args.epochs,patience=10,min_delta=1e-6,hidden=64,kernel=3,
        dilations=[1,2,4,8,16],parameters=sum(p.numel() for p in TemporalRefiner().parameters()),
        learning_rate=.001,weight_decay=.0001,batch_size=32,training_stride=4,normalizer=norm,
        train_windows=len(index),val_cases=len(cases),torch_version=str(torch.__version__),
        split_counts=dict(Counter(split for _,_,split in pairs)),mapping_audit=audit,
        dataset=str(args.dataset.resolve()),manifest_sha256=sha256((args.dataset/'dataset_manifest.json').read_bytes()).hexdigest(),
        split_sha256=sha256((args.dataset/'splits.json').read_bytes()).hexdigest(),
        test_masks_sha256=sha256((args.dataset/'baselines'/'mask_plans.json').read_bytes()).hexdigest(),
        code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        test_protocol='All seeds frozen before first test evaluation; identical 63-frame observable context',
        phase_protocol='Reference annotation knee-angle minimum +/-5 frames; not manually labeled events')
    write_json(output/'config.json',config)
    write_json(output/'splits.json',json.loads((args.dataset/'splits.json').read_text()))
    write_json(output/'training_windows.json',[dict(pair_id=i,start=a,stop=b) for i,a,b in index])
    write_json(output/'validation_masks.json',[plan.to_dict() for _,plan,_,_,_ in cases])
    write_json(output/'smoke.json',smoke(pairs,index,norm))
    runs=[];checkpoints={}
    for seed in seeds:
        folder=output/f'seed_{seed}';folder.mkdir()
        runs.append(train_one(pairs,index,norm,cases,seed,folder,args.epochs));checkpoints[seed]=folder/'best.pt'
    write_json(output/'frozen_checkpoints.json',runs)
    legacy=[MaskPlan.from_dict(p) for p in json.loads((args.dataset/'baselines'/'mask_plans.json').read_text())['plans']]
    evaluate_frozen(pairs,legacy,norm,checkpoints,output)
    plots(output,seeds)
    print(f'Completed: {output}',flush=True)
