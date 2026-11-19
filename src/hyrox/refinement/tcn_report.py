"""Post-hoc reporting of frozen predictions only; never trains or selects models."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from ..exports import write_json, write_table
from .evaluation import aggregate


def values(row):
    result={'jpe_px':row['joint_position_error_px'],'coverage':row['joint_coverage']}
    for joint in ('knee','hip'):
        count=sum(row[f'{s}_{joint}_recovered'] for s in ('left','right'))
        result[joint+'_mae_deg']=sum((row[f'{s}_{joint}_mae_deg'] or 0)*row[f'{s}_{joint}_recovered']
            for s in ('left','right'))/count if count else None
    return result


def compare(rows):
    linear=values(next(r for r in rows if r['method']=='linear'))
    tcns=[values(r) for r in rows if r['method'].startswith('tcn_')]
    result={}
    for key in linear:
        result['linear_'+key]=linear[key]
        valid=[r[key] for r in tcns if r[key] is not None]
        result['tcn_'+key+'_mean']=float(np.mean(valid)) if valid else None
        result['tcn_'+key+'_sd']=float(np.std(valid)) if valid else None
    return result


def report(output):
    output=Path(output)
    lengths=json.loads((output/'test_summary.json').read_text())
    methods=list(dict.fromkeys(r['method'] for r in lengths))
    overall=[dict(method=m,**aggregate([r for r in lengths if r['method']==m])) for m in methods]
    rows=[dict(scope='all',gap_frames='all',**compare(overall))]
    for gap in (5,10,20):rows.append(dict(scope='all',gap_frames=gap,**compare([r for r in lengths if r['gap_frames']==gap])))
    for file,key in [('phase_summary.json','phase'),('pattern_summary.json','pattern')]:
        data=json.loads((output/file).read_text())
        for condition in sorted({r[key] for r in data}):
            for gap in (5,10,20):
                rows.append(dict(scope=condition,gap_frames=gap,
                    **compare([r for r in data if r[key]==condition and r['gap_frames']==gap])))
    write_table(output/'comparison_mean_sd.csv',rows,tuple(rows[0]))
    lines=['# Frozen TCN vs Linear results','','Three-seed population SD, not a subject confidence interval.',
           'Both methods use the same 63-frame observed context. All metrics refer to hidden valid labels.','',
           '| Scope | Gap | Linear JPE | TCN JPE mean +/- SD | Linear knee | TCN knee mean +/- SD | Linear hip | TCN hip mean +/- SD |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        parts=[str(row['scope']),str(row['gap_frames'])]
        for metric in ('jpe_px','knee_mae_deg','hip_mae_deg'):
            a=row['linear_'+metric];b=row['tcn_'+metric+'_mean'];sd=row['tcn_'+metric+'_sd']
            parts += [f'{a:.4f}' if a is not None else 'N/A',f'{b:.4f} +/- {sd:.4f}' if b is not None else 'N/A']
        lines.append('| '+' | '.join(parts)+' |')
    lines += ['', 'Coverage for all listed eligible conditions is recorded in comparison_mean_sd.csv.',
              'reference_bottom is a reference-knee-angle-minimum +/-5 frame proxy, not manual event truth.']
    with (output/'COMPARISON.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    with (output/'test_metrics.csv').open(newline='') as f:raw=list(csv.DictReader(f))
    baseline={r['case_id']:r for r in raw if r['method']=='linear'}
    failures=[];seen=set()
    # Fixed first seed; select diverse worst-case diagnostics after evaluation, no retraining.
    for r in sorted([r for r in raw if r['method']=='tcn_5810'],
        key=lambda r:float(r['joint_position_error_px'])-float(baseline[r['case_id']]['joint_position_error_px']),reverse=True):
        if r['clip'] in seen:continue
        failures.append(dict(case_id=int(r['case_id']),clip=r['clip'],pattern=r['pattern'],side=r['side'],
            gap_frames=int(r['gap_frames']),start=int(r['start_frame']),stop=int(r['end_frame']),
            context_start=int(r['context_start']),context_end=int(r['context_end']),
            tcn_jpe_px=float(r['joint_position_error_px']),linear_jpe_px=float(baseline[r['case_id']]['joint_position_error_px'])))
        seen.add(r['clip'])
        if len(failures)==3:break
    write_json(output/'failure_cases.json',dict(seed=5810,selection='largest JPE deterioration, distinct clips, diagnostic only',cases=failures))
    failure_plot(output,failures)
    phase_plot(output,rows)


def failure_plot(output,failures):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .tcn import TemporalRefiner,canonical,pack
    from .experiment import load_pairs
    from .masking import MaskPlan,apply_mask,joint_indices
    from .data import JOINTS
    config=json.loads((output/'config.json').read_text());norm=config['normalizer']
    lookup={s.metadata['video_id']:canonical(s) for s,_,split in load_pairs(Path(config['dataset'])/'dataset_manifest.json') if split=='test'}
    model=TemporalRefiner();model.load_state_dict(torch.load(output/'seed_5810'/'best.pt',weights_only=True)['state_dict']);model.eval()
    fig,axes=plt.subplots(len(failures),2,figsize=(12,9))
    for axes_row,case in zip(axes,failures):
        s=lookup[case['clip']];p=MaskPlan(s.key,len(s.xy),case['start'],case['stop'],case['side'],case['pattern'],5810)
        _,h=apply_mask(s,p);a,b=case['context_start'],case['context_end']
        x,_,_,_=pack(s,a,b,h,norm)
        with torch.no_grad():pred=model(x[None])[0,:b-a].numpy()*norm['scale']+norm['mean']
        pred=pred*max(s.metadata['width'],s.metadata['height'])+[s.metadata['width']/2,s.metadata['height']/2]
        j=joint_indices(case['side'],case['pattern'])[0]
        for axis,ax in enumerate(axes_row):
            ref=np.where(s.observed[a:b,j],s.xy[a:b,j,axis],np.nan)
            ax.plot(np.arange(a,b),ref,label='Reference')
            ax.plot(np.arange(p.start,p.stop),pred[p.start-a:p.stop-a,j,axis],label='TCN seed 5810')
            ax.plot([p.start-1,p.stop],[s.xy[p.start-1,j,axis],s.xy[p.stop,j,axis]],'--',label='Linear')
            ax.axvspan(p.start,p.stop-1,alpha=.15,color='gray')
            ax.set(title=f"Clip {case['clip']} {JOINTS[j]} {'xy'[axis]}",xlabel='Source frame index',ylabel='Pixels');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'failure_trajectories.png',dpi=150);plt.close(fig)


def phase_plot(output,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    selected=[r for r in rows if r['scope']=='reference_bottom']
    for ax,metric,label in zip(axes,['jpe_px','knee_mae_deg','hip_mae_deg'],['JPE (px)','Knee MAE (degrees)','Hip MAE (degrees)']):
        ax.plot([r['gap_frames'] for r in selected],[r['linear_'+metric] for r in selected],'o-',label='Linear')
        ax.errorbar([r['gap_frames'] for r in selected],[r['tcn_'+metric+'_mean'] for r in selected],
                    yerr=[r['tcn_'+metric+'_sd'] for r in selected],fmt='o-',capsize=3,label='TCN mean +/- SD')
        ax.set(xlabel='Missing frames',ylabel=label);ax.set_xticks([5,10,20]);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Reference knee-angle minimum +/-5 frames (phase proxy, not manual events)')
    fig.tight_layout();fig.savefig(output/'bottom_comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    report(parser.parse_args().run)
