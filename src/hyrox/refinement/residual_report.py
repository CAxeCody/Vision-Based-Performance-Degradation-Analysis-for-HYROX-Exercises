"""Frozen residual experiment reporting. No fitting, model selection or training."""
import json
from pathlib import Path
import numpy as np
from ..exports import write_json,write_table
from .evaluation import aggregate
from .tcn_report import values


def method_group(method):
    return 'linear' if method=='linear' else method.split('_')[0]


def report(output):
    from .residual_experiment import read_metric_csv
    output=Path(output);config=json.loads((output/'config.json').read_text())
    summaries=json.loads((output/'summaries.json').read_text());comparison=[]
    conditions=list(dict.fromkeys((r['scope'],r['condition'],r['gap_frames']) for r in summaries))
    for scope,condition,gap in conditions:
        for model in ('linear','direct','unscaled','residual'):
            group=[values(r) for r in summaries if (r['scope'],r['condition'],r['gap_frames'])==(scope,condition,gap) and method_group(r['method'])==model]
            row=dict(scope=scope,condition=condition,gap_frames=gap,model=model)
            for metric in ('jpe_px','knee_mae_deg','hip_mae_deg','coverage'):
                data=[r[metric] for r in group if r[metric] is not None]
                row[metric+'_mean']=float(np.mean(data)) if data else None
                row[metric+'_sd']=float(np.std(data)) if data else None
            comparison.append(row)
    write_table(output/'comparison.csv',comparison,tuple(comparison[0]))
    write_json(output/'comparison.json',comparison)
    lines=['# Linear / Direct / Residual TCN frozen comparison','',
        'Residual = validation-scaled; unscaled = alpha 1. Mean +/- population SD across three seeds; not subject confidence intervals.','',
        '| Scope | Gap | Model | JPE px | Knee MAE deg | Hip MAE deg | Joint coverage |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in comparison:
        fields=[r['condition'],str(r['gap_frames']),r['model']]
        for metric in ('jpe_px','knee_mae_deg','hip_mae_deg','coverage'):
            value=r[metric+'_mean'];sd=r[metric+'_sd']
            fields.append('N/A' if value is None else f'{value:.5f} +/- {sd:.5f}')
        lines.append('| '+' | '.join(fields)+' |')
    with (output/'COMPARISON.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    raw=read_metric_csv(output/'test_metrics.csv')
    baseline={r['case_id']:r for r in raw if r['method']=='linear'}
    by_case={};deltas=[]
    for r in raw:
        if not r['method'].startswith(('residual_','unscaled_')):continue
        b=baseline[r['case_id']];v=values(aggregate([r]));bv=values(aggregate([b]))
        bucket='easy' if bv['jpe_px']<=config['easy_case_jpe_threshold_px'] else 'hard' if bv['jpe_px']>=config['hard_case_jpe_threshold_px'] else 'middle'
        row=dict(case_id=r['case_id'],clip=r['clip'],gap_frames=r['gap_frames'],pattern=r['pattern'],side=r['side'],
                 method=r['method'],difficulty=bucket)
        for metric in ('jpe_px','knee_mae_deg','hip_mae_deg'):
            row['linear_'+metric]=bv[metric];row['model_'+metric]=v[metric]
            row['delta_'+metric]=v[metric]-bv[metric] if v[metric] is not None and bv[metric] is not None else None
        deltas.append(row);by_case.setdefault((method_group(r['method']),r['case_id']),[]).append(row)
    for (group,case),rs in by_case.items():
        row=dict(rs[0],method=group+'_seedmean')
        for key in row:
            if key.startswith(('model_','delta_')):
                data=[r[key] for r in rs if r[key] is not None];row[key]=float(np.mean(data)) if data else None
        deltas.append(row)
    write_table(output/'case_deltas.csv',deltas,tuple(deltas[0]))
    counts=[];tolerance=config['per_case_tie_tolerance']
    for method in sorted({r['method'] for r in deltas}):
        for dimension,options in [('all',['all']),('difficulty',['easy','middle','hard']),('gap_frames',[5,10,20]),('pattern',['knee','hip','ankle','leg'])]:
            for value in options:
                selected=[r for r in deltas if r['method']==method and (dimension=='all' or r[dimension]==value)]
                for metric in ('jpe_px','knee_mae_deg','hip_mae_deg'):
                    differences=[r['delta_'+metric] for r in selected if r['delta_'+metric] is not None]
                    counts.append(dict(method=method,dimension=dimension,value=value,metric=metric,eligible_cases=len(differences),
                        improved=sum(d < -tolerance for d in differences),worsened=sum(d > tolerance for d in differences),
                        tied=sum(abs(d)<=tolerance for d in differences),
                        mean_case_delta=float(np.mean(differences)) if differences else None,
                        median_case_delta=float(np.median(differences)) if differences else None))
    write_table(output/'case_improvement_counts.csv',counts,tuple(counts[0]));write_json(output/'case_improvement_counts.json',counts)
    # Diverse cases chosen only for post-test diagnosis; never changes trained weights/alpha.
    means=[r for r in deltas if r['method']=='residual_seedmean'];examples={}
    for label,reverse in [('improved',False),('worsened',True)]:
        chosen=[];clips=set()
        for row in sorted(means,key=lambda r:r['delta_jpe_px'],reverse=reverse):
            if row['clip'] in clips:continue
            chosen.append(row);clips.add(row['clip'])
            if len(chosen)==3:break
        examples[label]=chosen
    write_json(output/'diagnostic_cases.json',examples)
    plots(output,comparison,deltas)


def plots(output,comparison,deltas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config=json.loads((output/'config.json').read_text());frozen=json.loads((output/'frozen_checkpoints.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,entry in zip(axes,frozen):
        history=json.loads((output/f'seed_{entry["seed"]}'/'history.json').read_text())
        trained=[r for r in history if r['epoch']>0]
        ax.plot([r['epoch'] for r in trained],[r['train_mse'] for r in trained],label='Train hidden MSE')
        ax.plot([r['epoch'] for r in history],[r['val_unscaled_mse'] for r in history],label='Val residual alpha=1')
        ax.axhline(history[0]['val_linear_mse'],linestyle='--',color='black',label='Val linear')
        ax.axvline(entry['best_epoch'],alpha=.3,color='red');ax.set(title=f"Seed {entry['seed']}, selected alpha={entry['alpha']}",xlabel='Epoch',ylabel='Normalized hidden MSE');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'loss_curves.png',dpi=150);plt.close(fig)
    for name,condition,models in [('all_models','all',['linear','direct','residual']),
                                   ('residual_detail','all',['linear','unscaled','residual']),
                                   ('bottom_comparison','reference_bottom',['linear','direct','residual'])]:
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,metric,label in zip(axes,['jpe_px','knee_mae_deg','hip_mae_deg'],['JPE (px)','Knee MAE (degrees)','Hip MAE (degrees)']):
            for model in models:
                rows=[r for r in comparison if r['condition']==condition and r['gap_frames'] in (5,10,20) and r['model']==model]
                ax.errorbar([r['gap_frames'] for r in rows],[r[metric+'_mean'] for r in rows],yerr=[r[metric+'_sd'] for r in rows],fmt='o-',capsize=3,label=model)
            ax.set(xlabel='Missing frames',ylabel=label);ax.set_xticks([5,10,20]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Same frozen cases and observable context; '+condition+' (mean +/- seed SD)')
        fig.tight_layout();fig.savefig(output/(name+'.png'),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    selected=[r for r in deltas if r['method']=='residual_seedmean']
    for bucket,color in [('easy','green'),('middle','orange'),('hard','red')]:
        group=[r for r in selected if r['difficulty']==bucket]
        axes[0].scatter([r['linear_jpe_px'] for r in group],[r['delta_jpe_px'] for r in group],s=8,alpha=.4,label=bucket,c=color)
    axes[0].axhline(0,color='black',linestyle='--');axes[0].set(xlabel='Linear case JPE (px)',ylabel='Residual minus Linear JPE (px)');axes[0].legend()
    axes[1].hist([r['delta_jpe_px'] for r in selected],bins=50);axes[1].axvline(0,color='red');axes[1].set(xlabel='Residual minus Linear JPE (px)',ylabel='Cases')
    fig.suptitle('Per-case three-seed mean metric differences; negative is improvement, not a pose ensemble')
    fig.tight_layout();fig.savefig(output/'case_differences.png',dpi=150);plt.close(fig)
