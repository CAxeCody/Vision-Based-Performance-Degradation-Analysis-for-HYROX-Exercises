"""Phase 4B offline ball tracking and uncertain target-contact evidence."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hyrox.pose import get_pose,file_hash
from hyrox.pipeline import analyze_pose,export_analysis
from hyrox.exports import write_table,write_json
from hyrox.exercises.wall_ball_tracking import validate_annotations,trajectory,contact_evidence
from hyrox.exercises.wall_ball_validity import assess


def render(images,rows,reps,annotation,output,fps):
    target=annotation['target'];w,h=annotation['width'],annotation['height']
    writer=cv2.VideoWriter(str(output/'tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():raise RuntimeError('Video encoder unavailable')
    try:
        for im,row in zip(images,rows):
            canvas=im.copy();f=row['frame_index']
            if target['bbox'] is not None and annotation['start_frame']<=f<annotation['end_frame']:
                x,y,bw,bh=target['bbox'];cv2.rectangle(canvas,(x,y),(x+bw,y+bh),(0,180,255),2)
            if not row['missing_detection']:
                x,y,bw,bh=[row['bbox_'+k] for k in ('x','y','w','h')];cv2.rectangle(canvas,(x,y),(x+bw,y+bh),(0,255,0),2)
            cv2.putText(canvas,f'frame {f} rep {row["rep_id"]} {row["reason"]} | contact UNVERIFIED',(15,35),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
            writer.write(canvas)
    finally:writer.release()
    frame=annotation['templates'][0]['frame'];fig,ax=plt.subplots(figsize=(12,7));ax.imshow(cv2.cvtColor(images[frame],cv2.COLOR_BGR2RGB))
    if target['bbox'] is not None:
        x,y,bw,bh=target['bbox'];ax.add_patch(plt.Rectangle((x,y),bw,bh,fill=False,color='orange',lw=2))
    ax.set_title(f'Target: {target["status"]}; source: {annotation["source"]}\nCorrect target/contact surface not verified');fig.tight_layout();fig.savefig(output/'target_roi.png');plt.close(fig)
    for rep in reps:
        local=[r for r in rows if r['rep_id']==rep['rep_id']]
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        axes[0].imshow(cv2.cvtColor(images[rep['start_frame']],cv2.COLOR_BGR2RGB))
        if target['bbox'] is not None:
            x,y,bw,bh=target['bbox'];axes[0].add_patch(plt.Rectangle((x,y),bw,bh,fill=False,color='orange'))
        # NaN splits lines, so missing intervals are never drawn as observations.
        xs=[r['center_x'] if not r['missing_detection'] else np.nan for r in local]
        ys=[r['center_y'] if not r['missing_detection'] else np.nan for r in local]
        axes[0].plot(xs,ys,'.-',color='cyan',ms=3);axes[0].set_title('Detected trajectory; gaps not connected')
        axes[1].plot([r['timestamp_s'] for r in local],ys,'.-');axes[1].invert_yaxis();axes[1].set_xlabel('Time (s)');axes[1].set_ylabel('Ball image y (px)');axes[1].grid()
        fig.suptitle(f'Rep {rep["rep_id"]}: image candidates, not verified ball ground truth');fig.tight_layout();fig.savefig(output/f'rep_{rep["rep_id"]}_trajectory.png');plt.close(fig)
    missing=[r for r in rows if r['missing_detection'] and r['rep_id'] is not None]
    chosen=missing[::max(1,len(missing)//6)][:6]
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax in axes.flat:ax.axis('off')
    for ax,row in zip(axes.flat,chosen):
        ax.imshow(cv2.cvtColor(images[row['frame_index']],cv2.COLOR_BGR2RGB));ax.set_title(f'Frame {row["frame_index"]}: {row["reason"]}',fontsize=9)
    fig.suptitle('Rejected/missing image matches (not necessarily invisible ball)');fig.tight_layout();fig.savefig(output/'tracking_failures.png');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=Path,required=True)
    p.add_argument('--annotations',type=Path,required=True);p.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_tracking'))
    p.add_argument('--contact-reviews',type=Path,help='Optional attributed human contact observations, not rule certification')
    a=p.parse_args();annotation=json.loads(a.annotations.read_text());video_hash=file_hash(a.video)
    pose=get_pose(a.video,Path('outputs/pose_cache'));cache_hash=file_hash(pose.cache_path)
    analysis=analyze_pose(pose,'wall_ball');images=[];c=cv2.VideoCapture(str(a.video))
    while True:
        ok,im=c.read()
        if not ok:break
        images.append(im)
    c.release();validate_annotations(annotation,pose.metadata['width'],pose.metadata['height'],len(images),video_hash)
    if len(images)!=len(pose.landmarks):raise ValueError('Frame synchronization mismatch')
    templates=[]
    for t in annotation['templates']:
        x,y,w,h=t['bbox'];templates.append(cv2.cvtColor(images[t['frame']][y:y+h,x:x+w],cv2.COLOR_BGR2GRAY))
    rows=trajectory(images,templates,annotation,pose.metadata['fps'],analysis.repetitions)
    extras=next(t.rows for t in analysis.exercise_result.supplements if t.filename=='wall_ball_repetitions.csv')
    bottoms={r['rep_id']:r['bottom_frame'] for r in extras}
    contact_reps=[dict(r,contact_start_frame=bottoms[r['rep_id']]+1) for r in analysis.repetitions]
    summaries,events,reviews=contact_evidence(rows,contact_reps,annotation['target'])
    human=[]
    if a.contact_reviews:
        human=json.loads(a.contact_reviews.read_text());seen=set()
        for item in human:
            rep=next((r for r in analysis.repetitions if r['rep_id']==item['rep_id']),None)
            if not rep or rep['rep_id'] in seen or not rep['start_frame']<=item['frame']<rep['end_frame']:raise ValueError('Invalid/duplicate reviewed rep/frame')
            if not item['reviewer'].strip() or not item['reason'].strip() or item['status'] not in {'Observed Contact Evidence','Possible Contact','No Visible Contact','Unverified'}:raise ValueError('Invalid contact review')
            seen.add(rep['rep_id']);s=next(s for s in summaries if s['rep_id']==rep['rep_id'])
            s.update(contact_evidence=item['status'],reason='Human observation: '+item['reason'])
            from hyrox.exercises.wall_ball_validity import Evidence
            reviews[rep['rep_id'],'target_contact']=Evidence(reason=item['status']+': '+item['reason']+'; correct-target rule verification still required',frame=item['frame'],source='human_review',reviewer=item['reviewer'])
    validity,checks,_=assess(pose,analysis,reviews=reviews)
    output=export_analysis(analysis,pose,a.output_root)
    for name,data in [('ball_trajectory.csv',rows),('contact_evidence.csv',summaries),('possible_contact_events.csv',events),('validity.csv',validity),('validity_checks.csv',checks)]:
        if data:write_table(output/name,data,tuple(data[0]))
        else:write_json(output/(name+'.empty.json'),dict(rows=0))
    write_json(output/'annotations.json',annotation);write_json(output/'human_contact_reviews.json',human)
    write_json(output/'tracking_manifest.json',dict(video_sha256=video_hash,cache_sha256=cache_hash,
        method='Two/multiple raw grayscale templates; normalized cross correlation',threshold=.60,ambiguity_margin=.04,max_step_px=70,
        reacquire_after_missing=3,proximity_px=15,score_is_probability=False,offline=True,
        limitation='Templates may use future frames; exploratory within-video baseline, not held-out evaluation',
        source_sha256=file_hash(Path(__file__).parent/'hyrox/exercises/wall_ball_tracking.py')))
    render(images,rows,analysis.repetitions,annotation,output,pose.metadata['fps'])
    assert file_hash(pose.cache_path)==cache_hash and file_hash(a.video)==video_hash
    print(output)
    for s in summaries:print(s)


if __name__=='__main__':main()
