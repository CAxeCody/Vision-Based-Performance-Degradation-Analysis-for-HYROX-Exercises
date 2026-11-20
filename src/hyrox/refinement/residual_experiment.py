"""One preregistered Residual TCN iteration; validation selection precedes frozen test."""
import argparse
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import uuid
import numpy as np
import torch
from ..exports import write_json,write_table
from .experiment import load_pairs
from .masking import make_plan,apply_mask,MaskPlan,PATTERNS,joint_indices
from .tcn import canonical,map_plan,fit_normalizer,validation_cases,windows,context_bounds,bottom_region,seed_all
from .residual_tcn import ResidualTCN,CHANNELS,cut_sequence,pack_input,loss_target,masked_loss,combine,augment_pair
from .evaluation import evaluate,aggregate

ALPHAS=(0.,.1,.25,.5,.75,1.)
SEEDS=(5810,5811,5812)


def build_validation(pairs,norm):
    entries=[]
    for s,plan,hidden,start,stop in validation_cases(pairs):
        corrupted,_=apply_mask(s,plan)
        packed=pack_input(cut_sequence(corrupted,start,stop),norm)
        target=cut_sequence(s,start,stop);h=hidden[start:stop]
        y,valid=loss_target(packed,target,h)
        entries.append(dict(packed=packed,target=target,hidden=h,y=y,valid=valid,plan=plan))
    return entries


def training_batch(pairs,index,ids,rng,norm,augment=True):
    items=[]
    for i in ids:
        pair_id,start,stop=index[i];target=cut_sequence(pairs[pair_id][0],start,stop);n=len(target.xy)
        for _ in range(100):
            gap=int(rng.choice([5,10,20]));side=str(rng.choice(['left','right']));pattern=str(rng.choice(list(PATTERNS)))
            if gap+2>n:continue
            first=int(rng.integers(1,n-gap));plan=make_plan(target,gap,pattern,side,0,start=first)
            source,hidden=apply_mask(target,plan)
            t=target
            if augment:
                aug=dict(flip=bool(rng.integers(2)),scale=float(rng.uniform(.9,1.1)),translation=rng.uniform(-.04,.04,2))
                source,t,hidden=augment_pair(source,target,hidden,aug)
            packed=pack_input(source,norm);y,valid=loss_target(packed,t,hidden)
            if valid.any():break
        else:raise ValueError('No interpolatable valid artificial-gap target in training window')
        items.append((packed.x,y,valid))
    return tuple(torch.stack([item[k] for item in items]) for k in range(3))


@torch.no_grad()
def validation_scores(model,entries,alphas=ALPHAS):
    model.eval();total={a:0. for a in alphas};count=0
    for offset in range(0,len(entries),32):
        batch=entries[offset:offset+32]
        x=torch.stack([e['packed'].x for e in batch]);y=torch.stack([e['y'] for e in batch]);v=torch.stack([e['valid'] for e in batch])
        delta=model(x);count+=int(v.sum())
        for a in alphas:total[a]+=float((a*delta-y).square().mean(-1)[v].sum())
    return {a:total[a]/count for a in alphas}


def smoke(pairs,index,norm):
    seed_all(7);model=ResidualTCN();rng=np.random.default_rng(7)
    x,y,v=training_batch(pairs,index,list(range(min(16,len(index)))),rng,norm,False)
    assert torch.count_nonzero(model(x))==0
    initial=float(masked_loss(model(x),y,v).detach());losses=[]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    for _ in range(50):
        model.train();optimizer.zero_grad();loss=masked_loss(model(x),y,v);loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('Nonfinite smoke loss/gradient')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
    if np.mean(losses[-5:])>=initial:raise ValueError('Residual smoke did not improve fixed-batch linear loss')
    return dict(initial_zero_residual=True,initial_linear_mse=initial,final_mean_mse=float(np.mean(losses[-5:])),
                steps=50,finite_gradients=True,losses=losses)


def train_seed(pairs,index,norm,entries,seed,folder,epochs):
    seed_all(seed);rng=np.random.default_rng(seed);model=ResidualTCN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    initial=validation_scores(model,entries,(1.,))[1.]
    best=initial;best_epoch=0;stale=0;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    history=[dict(epoch=0,train_mse=None,val_unscaled_mse=initial,val_linear_mse=initial)]
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(index));total=count=0
        for offset in range(0,len(order),32):
            x,y,v=training_batch(pairs,index,order[offset:offset+32],rng,norm)
            optimizer.zero_grad();loss=masked_loss(model(x),y,v)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*int(v.sum());count+=int(v.sum())
        val=validation_scores(model,entries,(1.,))[1.]
        history.append(dict(epoch=epoch,train_mse=total/count,val_unscaled_mse=val,val_linear_mse=initial))
        if val<best-1e-7:
            best=val;best_epoch=epoch;stale=0;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        print(f'residual seed={seed} epoch={epoch} train={total/count:.7f} val={val:.7f} linear={initial:.7f}',flush=True)
        if stale>=10:break
    model.load_state_dict(best_state);scores=validation_scores(model,entries)
    alpha=min(ALPHAS,key=lambda a:(scores[a],a))
    # Include epoch zero: a learned model cannot win merely by replacing the baseline.
    checkpoint=dict(state_dict=best_state,normalizer=norm,seed=seed,best_epoch=best_epoch,alpha=alpha,
                    best_unscaled_val_mse=best,selected_val_mse=scores[alpha],architecture='ResidualTCN64_RF63_9channels')
    with (folder/'best.pt').open('xb') as f:torch.save(checkpoint,f)
    write_json(folder/'history.json',history)
    write_json(folder/'validation_scaling.json',[dict(alpha=a,hidden_mse=scores[a]) for a in ALPHAS])
    return dict(seed=seed,best_epoch=best_epoch,epochs_run=history[-1]['epoch'],alpha=alpha,
                baseline_val_mse=initial,best_unscaled_val_mse=best,selected_val_mse=scores[alpha],
                checkpoint_sha256=sha256((folder/'best.pt').read_bytes()).hexdigest())


def read_metric_csv(path):
    strings={'clip','pattern','side','method','phase'}
    integers={'case_id','gap_frames','start_frame','end_frame','context_start','context_end'}
    rows=[]
    with Path(path).open(newline='') as f:
        for raw in csv.DictReader(f):
            row={}
            for k,v in raw.items():
                row[k]=v if k in strings else None if v=='' else int(v) if k in integers or k.endswith(('_eligible','_recovered')) else float(v)
            rows.append(row)
    return rows


@torch.no_grad()
def evaluate_once(pairs,plans,norm,direct,output,frozen):
    lookup={s.key:s for s,_,sp in pairs if sp=='test'};models={}
    for entry in frozen:
        seed=entry['seed'];model=ResidualTCN()
        model.load_state_dict(torch.load(output/f'seed_{seed}'/'best.pt',weights_only=True)['state_dict']);model.eval()
        models[seed]=(model,entry['alpha'])
    old_rows=read_metric_csv(direct/'test_metrics.csv');old_linear={r['case_id']:r for r in old_rows if r['method']=='linear'}
    rows=[];phase_rows=[];records=[];arrays={};max_delta=0.
    def collect(name,array):arrays.setdefault(name,[]).append(array)
    for case_id,legacy in enumerate(plans):
        s=lookup[legacy.sequence_key];plan=map_plan(legacy);corrupted,hidden=apply_mask(s,plan);start,stop=context_bounds(s,plan)
        target=cut_sequence(s,start,stop);packed=pack_input(cut_sequence(corrupted,start,stop),norm);h=hidden[start:stop]
        results={'linear':packed.linear}
        n=stop-start
        def pad(a,fill):return np.pad(a,[(0,63-n)]+[(0,0)]*(a.ndim-1),constant_values=fill)
        collect('raw_corrupted_xy',pad(packed.source.xy,np.nan));collect('raw_visibility',pad(packed.source.visibility,np.nan))
        collect('input_observed',pad(packed.source.observed,False));collect('artificial_hidden',pad(h,False))
        collect('linear_xy',pad(packed.linear.xy,np.nan));collect('unsupported',pad(packed.unsupported,False))
        collect('frame_valid',np.arange(63)<n)
        for seed,(model,alpha) in models.items():
            delta=model(packed.x[None])[0].numpy()
            scaled,provenance=combine(packed,delta,alpha);unscaled,_=combine(packed,delta,1.)
            results[f'residual_{seed}']=scaled;results[f'unscaled_{seed}']=unscaled
            collect(f'output_{seed}',pad(scaled.xy,np.nan));collect(f'provenance_{seed}',pad(provenance,0))
            collect(f'delta_normalized_{seed}',delta)
            if not np.array_equal(scaled.xy[packed.source.observed],packed.source.xy[packed.source.observed]):
                raise AssertionError('Observed points changed')
        common=dict(case_id=case_id,clip=s.metadata['video_id'],gap_frames=plan.length,pattern=plan.pattern,
                    side=plan.side,start_frame=plan.start,end_frame=plan.stop,context_start=start,context_end=stop)
        region=bottom_region(s,plan.side)
        for method,result in results.items():
            row=dict(**common,method=method,**evaluate(result,target,h));rows.append(row)
            if method=='linear':
                previous=old_linear[case_id]
                for field in common:
                    if previous[field]!=common[field]:raise AssertionError('Historical case alignment changed')
                max_delta=max(max_delta,abs(row['joint_position_error_px']-previous['joint_position_error_px']))
            if region is not None:
                for label,mask in [('reference_bottom',region[start:stop]),('other_frames',~region[start:stop])]:
                    phase_rows.append(dict(**common,method=method,phase=label,**evaluate(result,target,h & mask[:,None])))
        records.append(dict(**common,legacy_side=legacy.side,uninterpolatable_hidden=int((h & packed.unsupported).sum())))
    if max_delta>1e-10:raise AssertionError('Linear reference no longer matches historical comparison')
    # Direct results come from historical frozen models, never retrained or reselected.
    for row in old_rows:
        if row['method'].startswith('tcn_'):rows.append(dict(row,method=row['method'].replace('tcn_','direct_')))
    for row in read_metric_csv(direct/'phase_metrics.csv'):
        if row['method'].startswith('tcn_'):phase_rows.append(dict(row,method=row['method'].replace('tcn_','direct_')))
    write_table(output/'test_metrics.csv',rows,tuple(rows[0]));write_table(output/'phase_metrics.csv',phase_rows,tuple(phase_rows[0]))
    write_json(output/'test_cases.json',records)
    write_json(output/'prediction_provenance.json',dict(source='Human annotation trajectories with artificial masks; NOT MediaPipe',
        source_manifest=str(direct/'config.json'),codes={'0':'unavailable','1':'observed_unchanged','2':'linear_only','3':'linear_plus_nonzero_model_residual'},
        confidence='Unknown/NaN; never substitutes for original visibility',raw_cache_overwritten=False,
        linear_max_delta_from_history_px=max_delta,observed_points_bitwise_unchanged=True))
    with (output/'test_predictions.npz').open('xb') as f:
        np.savez_compressed(f,**{name:np.stack(values) for name,values in arrays.items()})
    summary=[]
    methods=list(dict.fromkeys(r['method'] for r in rows))
    for scope,data,key,conditions in [('all',rows,None,['all']),('pattern',rows,'pattern',list(PATTERNS)),
                                       ('phase',phase_rows,'phase',['reference_bottom','other_frames'])]:
        for condition in conditions:
            for method in methods:
                for gap in ('all',5,10,20):
                    selected=[r for r in data if r['method']==method and (gap=='all' or r['gap_frames']==gap)
                              and (key is None or r[key]==condition)]
                    summary.append(dict(scope=scope,condition=condition,method=method,gap_frames=gap,**aggregate(selected)))
    write_json(output/'summaries.json',summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct',type=Path,default=Path('outputs/tcn/20261029T044254Z-c4573092'))
    parser.add_argument('--diagnosis',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=Path('outputs/residual_tcn'))
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args();torch.set_num_threads(4)
    diagnostic=json.loads(args.diagnosis.read_text())
    if diagnostic['implementation_bug_found'] or not diagnostic['all_2234_physical_masks_match']:
        raise ValueError('Resolve diagnostic failures before residual training')
    direct=args.direct;old=json.loads((direct/'config.json').read_text());dataset=Path(old['dataset'])
    pairs=[(canonical(s),canonical(t),sp) for s,t,sp in load_pairs(dataset/'dataset_manifest.json')]
    norm=fit_normalizer(pairs)
    if norm!=old['normalizer']:raise ValueError('Frozen normalization/data changed')
    for file,key in [('splits.json','split_sha256'),('dataset_manifest.json','manifest_sha256'),('baselines/mask_plans.json','test_masks_sha256')]:
        if sha256((dataset/file).read_bytes()).hexdigest()!=old[key]:raise ValueError('Frozen dataset/split/mask file changed')
    index=[(i,a,b) for i,(s,_,sp) in enumerate(pairs) if sp=='train' for a,b in windows(s) if s.observed[a:b].any()]
    entries=build_validation(pairs,norm)
    baseline_jpe=[evaluate(e['packed'].linear,e['target'],e['hidden'])['joint_position_error_px'] for e in entries]
    output=args.output_root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);output.mkdir(parents=True,exist_ok=False)
    config=dict(direct_run=str(direct.resolve()),dataset=str(dataset),normalizer=norm,seeds=list(SEEDS),epochs=args.epochs,
        lr=.0003,weight_decay=.0001,batch_size=32,patience=10,min_delta=1e-7,dropout=.1,cpu_threads=4,
        train_windows=len(index),validation_cases=len(entries),input_channels=CHANNELS,
        parameters=sum(p.numel() for p in ResidualTCN().parameters()),receptive_field=63,hidden_channels=64,
        alpha_candidates=ALPHAS,selection='Best unscaled validation hidden MSE including epoch zero; alpha from fixed validation MSE grid',
        easy_case_jpe_threshold_px=float(np.median(baseline_jpe)),hard_case_jpe_threshold_px=float(np.quantile(baseline_jpe,.9)),
        thresholds_source='Validation linear per-case JPE only; diagnostic buckets, never test-tuned',
        mask_lengths=[5,10,20],training_augmentation='Same scale/translation/bilateral mirror as Direct, only interpolatable hidden GT supervised',
        label_loss='Artificially hidden AND valid label AND linear available. Observed points never changed.',
        no_endpoint_policy='Unavailable; no extrapolation, no hidden truth fill',
        norm_source='Training observations only',torch_version=str(torch.__version__),
        diagnostic_sha256=sha256(args.diagnosis.read_bytes()).hexdigest(),
        frozen_input_hashes={key:old[key] for key in ('manifest_sha256','split_sha256','test_masks_sha256')},
        direct_checkpoint_hashes={str(seed):sha256((direct/f'seed_{seed}'/'best.pt').read_bytes()).hexdigest() for seed in SEEDS},
        source_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        test_protocol='All models/alphas frozen before one formal test; historical Direct results imported unchanged',
        per_case_tie_tolerance=1e-6)
    write_json(output/'config.json',config);write_json(output/'diagnosis.json',diagnostic)
    write_json(output/'splits.json',json.loads((dataset/'splits.json').read_text()))
    write_json(output/'training_windows.json',[dict(pair_id=i,start=a,stop=b) for i,a,b in index])
    write_json(output/'validation_masks.json',[e['plan'].to_dict() for e in entries])
    write_json(output/'smoke.json',smoke(pairs,index,norm))
    frozen=[]
    for seed in SEEDS:
        folder=output/f'seed_{seed}';folder.mkdir()
        frozen.append(train_seed(pairs,index,norm,entries,seed,folder,args.epochs))
    write_json(output/'frozen_checkpoints.json',frozen)
    plans=[MaskPlan.from_dict(p) for p in json.loads((dataset/'baselines'/'mask_plans.json').read_text())['plans']]
    evaluate_once(pairs,plans,norm,direct,output,frozen)
    from .residual_report import report
    report(output)
    print(f'Completed residual experiment: {output}',flush=True)


if __name__=='__main__':main()
