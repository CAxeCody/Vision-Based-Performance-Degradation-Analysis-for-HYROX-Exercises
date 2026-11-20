"""Static scientific event-timeline figure from the saved evaluation tables."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path('results/latest_lunge/evaluation')
with (root/'event_comparison.csv').open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
record = json.loads((root/'evaluation.json').read_text())
fig, axes = plt.subplots(5, 1, figsize=(10, 7.5), sharex=True)
for ax, source in zip(axes, record['sources']):
    video = source['video']
    selected = [r for r in rows if r['video']==video]
    ax.axhline(1,color='#dddddd',lw=1,zorder=0)
    ax.axhline(0,color='#dddddd',lw=1,zorder=0)
    for r in selected:
        t = float(r['manual_bottom_s'])
        if r['status']=='matched':
            p = float(r['predicted_bottom_s'])
            ax.plot([t,p],[1,0],color='#b8c4cf',lw=1,zorder=1)
            ax.scatter([t],[1],marker='o',c='#2463a6',s=55,zorder=3)
            ax.scatter([p],[0],marker='x',c='#bb5b00',s=70,linewidths=2,zorder=3)
        elif r['status']=='missed':
            ax.scatter([t],[1],marker='v',c='#bd2532',s=65,zorder=3)
        else:
            ax.scatter([t],[1],marker='D',facecolors='none',edgecolors='#666666',s=48,zorder=3)
    ax.set_yticks([0,1],['Detector','Manual'],fontsize=9)
    ax.set_ylim(-.45,1.5)
    ax.set_title(video,loc='left',fontsize=10,fontweight='bold',pad=1)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.15)
axes[-1].set_xlim(-.15,13.5)
axes[-1].set_xlabel('Time from video start (seconds)')
handles = [Line2D([],[],marker='o',ls='',color='#2463a6',label='Matched manual bottom'),
           Line2D([],[],marker='v',ls='',color='#bd2532',label='Missed manual bottom'),
           Line2D([],[],marker='x',ls='',color='#bb5b00',label='Accepted detector bottom'),
           Line2D([],[],marker='D',ls='',markerfacecolor='none',color='#666666',label='Partial cycle (not scored)')]
fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.015),fontsize=9)
fig.suptitle('Lunge baseline vs manual bottom events',x=.12,ha='left',fontsize=16,fontweight='bold')
fig.text(.12,.935,'18 complete manual cycles; 10 matched, 8 missed. Matching tolerance: ±0.25 s.',fontsize=10)
fig.subplots_adjust(top=.88,bottom=.16,hspace=.6,left=.12,right=.97)
fig.savefig(root/'event_timeline.png',dpi=150,facecolor='white')
plt.close(fig)
