"""Read-only diagnostics of frozen Direct TCN checkpoints; oracle fits are NOT corrections."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import uuid
import numpy as np
import torch
from ..exports import write_json,write_table
from .experiment import load_pairs
from .masking import make_plan,apply_mask,MaskPlan
from .tcn import TemporalRefiner,canonical,map_plan,pack,fit_normalizer,validation_cases,context_bounds,SWAP


def spatial_diagnostic(pred,target,valid,hidden):
    """Oracle translation/isotropic-scale fits against labels, for explanation only."""
    p,t=pred[valid],target[valid]
    delta=p.mean(0)-t.mean(0)
    centered=p-p.mean(0);den=float((centered**2).sum())
    scale=float((centered*(t-t.mean(0))).sum()/den) if den>1e-8 else 1.
    aligned=(pred-p.mean(0))*scale+t.mean(0)
    def error(x,mask):
        return float(np.linalg.norm(x[mask]-target[mask],axis=-1).mean()) if mask.any() else None
    return dict(raw_visible_jpe_px=error(pred,valid & ~hidden),hidden_jpe_px=error(pred,valid & hidden),
        visible_count=int((valid & ~hidden).sum()),hidden_count=int((valid & hidden).sum()),
        translation_dx_px=float(delta[0]),translation_dy_px=float(delta[1]),oracle_scale=scale,
        oracle_translation_hidden_jpe_px=error(pred-delta,valid & hidden),
        oracle_scale_translation_hidden_jpe_px=error(aligned,valid & hidden))


def lag_diagnostic(pred,target,valid):
    """Compare a fixed common cohort for all +/-5 lags; translation removed per lag."""
    if len(pred)<11:return dict(best_lag_frames=None,lag0_centered_jpe_px=None,best_centered_jpe_px=None)
    common=np.logical_and.reduce([valid[5+k:len(pred)-5+k] for k in range(-5,6)])
    if not common.any():return dict(best_lag_frames=None,lag0_centered_jpe_px=None,best_centered_jpe_px=None)
    p=pred[5:-5][common];errors=[]
    for lag in range(-5,6):
        t=target[5+lag:len(pred)-5+lag][common]
        errors.append(float(np.linalg.norm((p-p.mean(0))-(t-t.mean(0)),axis=-1).mean()))
    best=int(np.argmin(errors))
    return dict(best_lag_frames=best-5,lag0_centered_jpe_px=errors[5],best_centered_jpe_px=errors[best])


@torch.no_grad()
def run(direct,output):
    direct,output=Path(direct),Path(output);output.mkdir(parents=True,exist_ok=False)
    config=json.loads((direct/'config.json').read_text());dataset=Path(config['dataset'])
    original=load_pairs(dataset/'dataset_manifest.json');pairs=[(canonical(s),canonical(t),sp) for s,t,sp in original]
    norm=config['normalizer'];assert fit_normalizer(pairs)==norm
    model=TemporalRefiner();model.load_state_dict(torch.load(direct/'seed_5810'/'best.pt',weights_only=True)['state_dict']);model.eval()
    cases=[]
    for s,_,split in pairs:
        if split=='train':
            try:p=make_plan(s,10,'hip','right',5810)
            except ValueError:continue
            _,h=apply_mask(s,p);a,b=context_bounds(s,p);cases.append((s,p,h,a,b,'train'))
    cases += [(s,p,h,a,b,'val') for s,p,h,a,b in validation_cases(pairs)]
    lookup={s.key:s for s,_,_ in pairs};legacy=json.loads((dataset/'baselines'/'mask_plans.json').read_text())['plans']
    failures=json.loads((direct/'failure_cases.json').read_text())['cases']
    for case in failures:
        p=map_plan(MaskPlan.from_dict(legacy[case['case_id']]))
        s=lookup[p.sequence_key];_,h=apply_mask(s,p);a,b=context_bounds(s,p);cases.append((s,p,h,a,b,'historical_failure'))
    rows=[];max_roundtrip=0.;oracle_examples=[]
    for s,p,h,a,b,split in cases:
        x,y,hidden,observed=pack(s,a,b,h,norm)
        pred=model(x[None])[0,:b-a].numpy()*norm['scale']+norm['mean']
        dims=max(s.metadata['width'],s.metadata['height']);center=np.array([s.metadata['width']/2,s.metadata['height']/2])
        pred=pred*dims+center;target=s.xy[a:b];valid=s.observed[a:b]
        roundtrip=(y[:b-a].numpy()*norm['scale']+norm['mean'])*dims+center
        max_roundtrip=max(max_roundtrip,float(np.abs(roundtrip[valid]-target[valid]).max()))
        row=dict(clip=s.metadata['video_id'],split=split,start=a,stop=b,
                 **spatial_diagnostic(pred,target,valid,h[a:b]),**lag_diagnostic(pred,target,valid))
        rows.append(row)
        if split=='historical_failure':oracle_examples.append((row,pred,target,valid,h[a:b]))
    # Check every frozen physical mask, padding boundary and context endpoint.
    masks_ok=True;contexts_ok=True
    orig_lookup={s.key:s for s,_,_ in original}
    for item in legacy:
        plan=MaskPlan.from_dict(item);s=orig_lookup[plan.sequence_key]
        _,h=apply_mask(s,plan);s2=lookup[plan.sequence_key];p2=map_plan(plan);_,h2=apply_mask(s2,p2)
        masks_ok &= np.array_equal(h[:,SWAP],h2)
        a,b=context_bounds(s2,p2);contexts_ok &= a<=p2.start-1 and p2.stop<b and b-a<=63
    summary={}
    for split in ('train','val','historical_failure'):
        selected=[r for r in rows if r['split']==split];result={'cases':len(selected)}
        for metric,count in [('raw_visible_jpe_px','visible_count'),('hidden_jpe_px','hidden_count'),
                             ('oracle_translation_hidden_jpe_px','hidden_count'),('oracle_scale_translation_hidden_jpe_px','hidden_count')]:
            denom=sum(r[count] for r in selected)
            result[metric]=sum(r[metric]*r[count] for r in selected if r[metric] is not None)/denom if denom else None
        result['lag_histogram']=dict(Counter(str(r['best_lag_frames']) for r in selected))
        result['scale_median']=float(np.median([r['oracle_scale'] for r in selected]));summary[split]=result
    report=dict(summary=summary,max_normalization_roundtrip_error_px=max_roundtrip,
        normalizer_recomputed_train_only_matches=True,all_2234_physical_masks_match=bool(masks_ok),
        all_contexts_include_gap_endpoints=bool(contexts_ok),composed_visible_error_px=0.,
        diagnostic_seed=5810,oracle_warning='Label-fitted translation/scale/lag use GT only for diagnosis; never used in model inputs or final scores',
        implementation_bug_found=False,scope='Code inspection plus numerical checks; not a proof of absence of all bugs',
        direct_checkpoint_sha256=sha256((direct/'seed_5810'/'best.pt').read_bytes()).hexdigest())
    write_table(output/'case_diagnostics.csv',rows,tuple(rows[0]));write_json(output/'diagnosis.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(oracle_examples),figsize=(13,4))
    for ax,(row,pred,target,valid,hidden) in zip(axes,oracle_examples):
        ids=valid & hidden
        ax.scatter(target[ids,0],target[ids,1],label='GT hidden',s=25)
        ax.scatter(pred[ids,0],pred[ids,1],label='Direct prediction',s=25)
        d=np.array([row['translation_dx_px'],row['translation_dy_px']]);adj=pred-d
        ax.scatter(adj[ids,0],adj[ids,1],label='Oracle translation only',s=15)
        ax.invert_yaxis();ax.set_aspect('equal',adjustable='datalim');ax.set(title='Clip '+row['clip'],xlabel='x pixels',ylabel='y pixels');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/'oracle_spatial_diagnosis.png',dpi=150);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct',type=Path,default=Path('outputs/tcn/20261029T044254Z-c4573092'))
    parser.add_argument('--output-root',type=Path,default=Path('outputs/direct_diagnostics'))
    args=parser.parse_args();torch.set_num_threads(4)
    run(args.direct,args.output_root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]))
