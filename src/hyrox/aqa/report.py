"""Readable evidence, comparable method coverage, and optional static plots."""
from html import escape
import json

from .evaluation import DIMENSIONS, dimension_state


def write_report(output, result, video=None):
    rows=result['records'];findings=result['findings']
    # Optional plotting dependency already used by the historical experiments.
    plotted=False
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        plt=None
    if plt is not None:
        nrows=(len(result['definitions'])+1)//2
        fig,axes=plt.subplots(nrows,2,figsize=(13,nrows*3),constrained_layout=True)
        for ax,spec in zip(axes.flat,result['definitions']):
            key=spec['key'];ff=[f for f in findings if f['metric']==key]
            for gi,g in enumerate(result['comparison_groups']):
                good=[r for r in rows if r['rep_id'] in g['rep_ids'] and r['eligible'] and r['metrics'][key]['value'] is not None]
                ax.plot([r['rep_id'] for r in good],[r['metrics'][key]['value'] for r in good],'.-',color='#486b83',label='measured' if gi==0 else None)
            flagged=[f for f in ff if f['status']=='review']
            ax.scatter([f['rep_id'] for f in flagged],[f['value'] for f in flagged],marker='D',color='#9333a8',label='review candidate',zorder=4)
            stable=[f for f in ff if f['reference_median'] is not None and len(f['reference_rep_ids'])>=3]
            for g in result['comparison_groups']:
                match=[f for f in stable if f['comparison_group']==g['group_id']]
                if match and g['rep_ids']:
                    center,tolerance=match[0]['reference_median'],match[0]['tolerance']
                    xs=[min(g['rep_ids'])-.4,max(g['rep_ids'])+.4]
                    ax.plot(xs,[center]*2,color='gray',ls='--',lw=1)
                    ax.fill_between(xs,center-tolerance,center+tolerance,color='#adb9c0',alpha=.17)
            ax.set(title=key,xlabel='Frozen Rep ID',ylabel=spec['unit'])
            ax.grid(alpha=.15)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle('Within-video measurements and reference bands — NOT technique pass/fail scores',fontsize=13)
        fig.savefig(output/'metric_comparison.png',dpi=140);plt.close(fig);plotted=True
    e=lambda v:escape(str(v))
    cells=[]
    for row in rows:
        rid=row['rep_id']
        states=[dimension_state(findings,rid,d) for d in DIMENSIONS]
        cells.append('<tr><td>'+str(rid)+'</td><td>'+f"{row['start_frame']/result['fps']:.2f}–{row['end_frame']/result['fps']:.2f}"+'</td>'+''.join(
            '<td class="'+s+'">'+e(s.replace('_',' '))+'</td>' for s in states)+'<td>'+e('; '.join(row['blocked_reasons']))+'</td></tr>')
    cards=[]
    grouped={}
    for cue in result['review_cues']:
        grouped.setdefault((cue['rep_id'],cue['dimension']),[]).append(cue)
    for (rid,dimension),items in sorted(grouped.items()):
        c=next((x for x in items if 'phase_differences_s' in x),items[0])
        extra=''
        if 'phase_differences_s' in c:
            extra='<p>Exact phase comparison with Rep '+str(c['comparison_rep_id'])+': '+e(', '.join(f'{k}: {v:+.3f} s' for k,v in c['phase_differences_s'].items()))+'. These differences sum to the corresponding interval difference.</p>'
        replay=''
        if video:
            replay='<a href="'+escape(video.as_uri()+f"#t={c['evidence_start_s']:.3f},{c['evidence_end_s']:.3f}",quote=True)+'">Open original interval</a>'
        facts=''.join('<li>'+e(x['observation'])+f" [{x['evidence_start_s']:.2f}–{x['evidence_end_s']:.2f} s]"+'</li>' for x in items)
        cards.append(f"<article><h3>Rep {rid} · {e(dimension)}</h3><ul>{facts}</ul>{extra}<p>{e(c['review_action'])}</p>{replay}<p><a href='{e(c['source_url'])}'>Qualitative coaching context</a> — not a numerical threshold.</p></article>")
    comparisons=[]
    for name,ff in result['ablations'].items():
        comps=[f for f in ff if f['status']!='reference' and f['rep_id'] not in result['reference_rep_ids']]
        comparisons.append('<tr>'+''.join('<td>'+e(v)+'</td>' for v in (name,len(comps),sum(f['status']=='review' for f in comps),sum(f['status']=='unverified' for f in comps),len({f['rep_id'] for f in comps if f['status']=='review'})))+'</tr>')
    definitions=''.join('<tr><td>'+e(m['key'])+'</td><td>'+e(m['unit'])+'</td><td>'+e(m['definition'])+'</td></tr>' for m in result['definitions'])
    image='<img class="chart" src="metric_comparison.png" alt="Per-repetition kinematic measurements">' if plotted else ''
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball AQA review</title>
<style>body{{max-width:1160px;margin:32px auto;padding:0 22px;font:16px/1.6 system-ui;color:#263744;background:#f9fafb}}h1,h2,h3{{line-height:1.25}}table{{width:100%;border-collapse:collapse;background:white;font-size:13px}}td,th{{padding:9px;border:1px solid #d9e0e5;text-align:left}}article{{background:white;border-left:4px solid #9333a8;padding:12px 20px;margin:18px 0}}.review{{background:#f4e7fa}}.unverified{{color:#7b5960}}.chart{{width:100%}}.note{{padding:16px;background:#e8eef3}}a{{color:#165b86}}</style>
<h1>Wall Ball · movement quality review</h1><p>Video {e(result['video_id'])} · frozen run {e(result['run_id'])}</p>
<div class="note">Reference Reps: {e(result['reference_rep_ids'])}. These are within-video references, not expert demonstrations. Groups: {e('; '.join(g['group_id']+' '+str(g['rep_ids']) for g in result['comparison_groups']))}. Comparisons never cross these reviewed view/take groups. Purple flags mean a measured change worth reviewing; they are not invalid reps. Quality and fatigue scores remain unavailable. Depth/contact decisions are unchanged.</div>
<h2>Where to review</h2>{''.join(cards) or '<p>No supported candidates under the current reference and tolerances. This does not establish good technique.</p>'}
<h2>Every repetition</h2><table><tr><th>Rep</th><th>Interval (s)</th>{''.join('<th>'+e(d)+'</th>' for d in DIMENSIONS)}<th>Source restriction</th></tr>{''.join(cells)}</table>
<h2>Same-input method comparison</h2><p>Candidate counts and availability are operational results, not precision or recall. Duration-only supports rhythm only. Multi-feature uses the initial setting; stable multi-feature also requires timing to survive three smoothing settings.</p>
<table><tr><th>Method</th><th>Metric comparisons</th><th>Review flags</th><th>Unavailable</th><th>Reps flagged</th></tr>{''.join(comparisons)}</table>
<h2>Measurements</h2>{image}<h2>Metric definitions</h2><table><tr><th>Metric</th><th>Unit</th><th>Meaning</th></tr>{definitions}</table>
<h2>Independent evaluation</h2><p><a href="human_review_blank.csv">Blind review sheet</a> · <a href="assessment.json">Full measured evidence</a> · <a href="evaluation.json">Label-based evaluation status</a>. Review videos before reading predictions. Missing labels are never fabricated.</p>
<h2>Limits</h2><ul>{''.join('<li>'+e(t)+'</li>' for t in result['limitations'])}</ul></html>'''
    (output/'report.html').write_text(html,encoding='utf-8')
