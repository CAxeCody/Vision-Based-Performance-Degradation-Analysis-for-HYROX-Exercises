"""Phase 4C: prepare frozen predictions, annotate raw frames, evaluate human labels."""
import argparse
import csv
import json
from datetime import datetime,timezone
from pathlib import Path
import uuid
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hyrox.pose import file_hash
from hyrox.exports import write_json,write_table
from hyrox.exercises.wall_ball_evaluation import selected_frames,run_alternatives,validate_labels,metrics,iou


def create_dir(root):
    p=Path(root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);p.mkdir(parents=True,exist_ok=False);return p


def read_video(path):
    c=cv2.VideoCapture(str(path));fps=c.get(cv2.CAP_PROP_FPS);images=[]
    try:
        while True:
            ok,im=c.read()
            if not ok:break
            images.append(im)
    finally:c.release()
    if not images:raise ValueError('No decoded video')
    return images,fps


def load_manifest(experiment):
    p=experiment/'manifest.json';m=json.loads(p.read_text());m['manifest_sha256']=file_hash(p);return m


def prepare(a):
    images,fps=read_video(a.video);source=a.baseline
    annotation=json.loads((source/'annotations.json').read_text())
    if annotation['video_sha256']!=file_hash(a.video):raise ValueError('Wrong source video')
    frames=selected_frames()
    if len(images)!=213:raise ValueError('This pilot frame plan is for the inspected 213-frame video')
    output=create_dir('outputs/ball_evaluation');(output/'frames').mkdir()
    manifest=dict(video=str(a.video.resolve()),video_sha256=file_hash(a.video),width=images[0].shape[1],height=images[0].shape[0],fps=fps,
        frames=frames,baseline=str(source.resolve()),baseline_sha256=file_hash(source/'ball_trajectory.csv'),
        initialization=dict(frame=55,bbox=annotation['templates'][0]['bbox'],source=annotation['source']),
        iou_threshold=.5,methods=['template','csrt','shape_motion'],
        parameters=dict(csrt='OpenCV defaults; init55; no manual resets',shape_motion=dict(gray_max=65,width=[40,95],height=[40,100],circularity_min=.55,motion_delta=20,motion_fraction=.02)),
        opencv_version=cv2.__version__,code_sha256=file_hash(Path(__file__).parent/'hyrox/exercises/wall_ball_evaluation.py'),
        limitation='Same previously inspected video, not pristine held-out data. No label-driven parameter/model selection. All frame strata are candidates, not labels.')
    write_json(output/'manifest.json',manifest)
    for r in frames:cv2.imwrite(str(output/'frames'/f'{r["frame"]:04d}.png'),images[r['frame']])
    predictions=run_alternatives(images,annotation)
    with (source/'ball_trajectory.csv').open(newline='') as f:old=list(csv.DictReader(f))
    if len(old)!=len(images):raise ValueError('Baseline frame count mismatch')
    predictions['template']=[None if r['missing_detection']=='True' else [float(r['bbox_'+k]) for k in ('x','y','w','h')] for r in old]
    write_json(output/'predictions.json',predictions)
    write_json(output/'prediction_lock.json',dict(sha256=file_hash(output/'predictions.json'),manifest_sha256=file_hash(output/'manifest.json')))
    stats=[]
    for method,boxes in predictions.items():
        for split in ('development','audit_test'):
            cohort=[r for r in frames if r['split']==split]
            stats.append(dict(method=method,split=split,frames=len(cohort),emitted_candidates=sum(boxes[r['frame']] is not None for r in cohort),
                precision=None,recall=None,center_error_px=None,tracking_coverage=None,status='PENDING_HUMAN_LABELS'))
    stats.append(dict(method='yolo',split='all',frames=len(frames),emitted_candidates=None,precision=None,recall=None,center_error_px=None,tracking_coverage=None,status='NOT_RUN_NO_LOCAL_MODEL'))
    write_table(output/'method_status.csv',stats,tuple(stats[0]))
    # Blind annotation sheet contains no automatic boxes.
    fig,axes=plt.subplots(9,6,figsize=(18,22))
    for ax,r in zip(axes.flat,frames):ax.imshow(cv2.cvtColor(images[r['frame']],cv2.COLOR_BGR2RGB));ax.set_title(str(r['frame']),fontsize=9);ax.axis('off')
    fig.suptitle('54 raw frames; no ground truth or predicted boxes');fig.tight_layout();fig.savefig(output/'annotation_sheet.png',dpi=110);plt.close(fig)
    # Predictions are separate, never used to prepopulate human annotations.
    fig,axes=plt.subplots(3,1,figsize=(12,9))
    for ax,(method,boxes) in zip(axes,predictions.items()):
        ys=[b[1]+b[3]/2 if b is not None else np.nan for b in boxes]
        ax.plot(np.arange(len(boxes))/fps,ys,'.-',ms=2);ax.invert_yaxis();ax.set_title(method+' candidates: not ground truth');ax.grid();ax.set_ylabel('Image y (px)')
    axes[-1].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(output/'candidate_trajectories.png');plt.close(fig)
    chosen=[60,68,83,110,122,138,164,176,193]
    fig,axes=plt.subplots(3,3,figsize=(16,10))
    colors={'template':'cyan','csrt':'orange','shape_motion':'magenta'}
    for ax,f in zip(axes.flat,chosen):
        ax.imshow(cv2.cvtColor(images[f],cv2.COLOR_BGR2RGB))
        for method,boxes in predictions.items():
            b=boxes[f]
            if b is not None:ax.add_patch(plt.Rectangle(b[:2],b[2],b[3],fill=False,color=colors[method],label=method))
        handles,labels=ax.get_legend_handles_labels()
        if handles:ax.legend(fontsize=7)
        ax.set_title(f'Frame {f}: predictions only');ax.axis('off')
    fig.tight_layout();fig.savefig(output/'candidate_comparison.png');plt.close(fig)
    # Preserve Phase4B contact evidence; do not choose a new winner using unlabeled coverage.
    with (source/'contact_evidence.csv').open(newline='') as f:contact=list(csv.DictReader(f))
    write_table(output/'retained_contact_evidence.csv',contact,tuple(contact[0]))
    print(output);print(stats)


def annotate(a):
    m=load_manifest(a.experiment);labels=[]
    if a.resume:
        saved=json.loads(a.resume.read_text())
        if saved['manifest_sha256']!=m['manifest_sha256'] or saved['reviewer']!=a.reviewer:raise ValueError('Resume identity mismatch')
        labels=saved['labels']
    session=create_dir(a.experiment/'annotations')
    print('b=visible box, p=partially occluded (only if full extent locatable), n=not visible, u=uncertain, q=save/quit')
    def save():
        path=session/f'labels_{len(labels):03d}.json'
        if not path.exists():write_json(path,dict(source='human_annotation',reviewer=a.reviewer,video_sha256=m['video_sha256'],manifest_sha256=m['manifest_sha256'],labels=labels))
        print(path)
    for r in m['frames']:
        if any(l['frame']==r['frame'] for l in labels):continue
        image=cv2.imread(str(a.experiment/'frames'/f'{r["frame"]:04d}.png'))
        title=f'Frame {r["frame"]}: b visible / p partial / n invisible / u uncertain / q quit'
        cv2.imshow(title,image)
        key=cv2.waitKey(0)&255;cv2.destroyAllWindows()
        if key==ord('q'):save();return
        if key not in map(ord,'bpnu'):save();raise ValueError('Unsupported key; resume saved progress')
        state={ord('b'):'visible',ord('p'):'partial',ord('n'):'not_visible',ord('u'):'uncertain'}[key];box=None
        if state in ('visible','partial'):
            box=list(map(int,cv2.selectROI('Tight full-ball box; if extent uncertain cancel and label uncertain',image,showCrosshair=True)));cv2.destroyAllWindows()
            if min(box[2:])<=0:state='uncertain';box=None
        labels.append(dict(frame=r['frame'],state=state,bbox=box));save()
    print('Complete. Run evaluate with the final snapshot above.')


def evaluate(a):
    m=load_manifest(a.experiment);labels=json.loads(a.labels.read_text());validate_labels(labels,m)
    lock=json.loads((a.experiment/'prediction_lock.json').read_text())
    if lock['manifest_sha256']!=m['manifest_sha256'] or lock['sha256']!=file_hash(a.experiment/'predictions.json'):raise ValueError('Frozen experiment changed')
    predictions=json.loads((a.experiment/'predictions.json').read_text());out=create_dir(a.experiment/'evaluations');table=[]
    lookup={r['frame']:r for r in m['frames']}
    for method,boxes in predictions.items():
        for split in ('development','audit_test'):
            for category in ['all','visible','partial']:
                cohort=[r for r in labels['labels'] if lookup[r['frame']]['split']==split and (category=='all' or r['state']==category)]
                table.append(dict(method=method,split=split,category=category,**metrics(cohort,boxes,m['iou_threshold'])))
    write_table(out/'metrics.csv',table,tuple(table[0]));write_json(out/'labels.json',labels)
    fig,axes=plt.subplots(3,1,figsize=(12,9))
    gt={r['frame']:r for r in labels['labels']}
    for ax,(method,boxes) in zip(axes,predictions.items()):
        fs=sorted(gt);ys=[gt[f]['bbox'][1]+gt[f]['bbox'][3]/2 if gt[f]['bbox'] else np.nan for f in fs]
        ax.scatter(fs,ys,label='human',c='black',s=12)
        ax.scatter(fs,[boxes[f][1]+boxes[f][3]/2 if boxes[f] else np.nan for f in fs],label=method,s=10)
        ax.invert_yaxis();ax.legend();ax.grid();ax.set_ylabel('Image y (px)')
    axes[-1].set_xlabel('Frame');fig.tight_layout();fig.savefig(out/'human_prediction_centers.png');plt.close(fig)
    for method,boxes in predictions.items():
        failures=[r for r in labels['labels'] if r['state']!='uncertain' and ((r['bbox'] is None and boxes[r['frame']] is not None) or (r['bbox'] is not None and (boxes[r['frame']] is None or iou(r['bbox'],boxes[r['frame']])<.5)))]
        for page,start in enumerate(range(0,len(labels['labels']),9)):
            fig,axes=plt.subplots(3,3,figsize=(15,10))
            for ax in axes.flat:ax.axis('off')
            for ax,r in zip(axes.flat,labels['labels'][start:start+9]):
                im=cv2.imread(str(a.experiment/'frames'/f'{r["frame"]:04d}.png'));ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                for box,color in [(r['bbox'],'lime'),(boxes[r['frame']],'orange')]:
                    if box is not None:ax.add_patch(plt.Rectangle(box[:2],box[2],box[3],fill=False,color=color))
                ax.set_title(f'{r["frame"]}: {r["state"]}',fontsize=9)
            fig.suptitle(f'{method}: human green; prediction orange');fig.tight_layout();fig.savefig(out/f'{method}_comparison_{page}.png');plt.close(fig)
        write_json(out/f'{method}_failures.json',failures)
    print(out);print(table)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('prepare');s.add_argument('--video',type=Path,default=Path('data/wall_ball1.mp4'))
    s.add_argument('--baseline',type=Path,default=Path('outputs/wall_ball_tracking/2746e9f7bedd37f9/20261029T064723Z-a698b93d'))
    s=sub.add_parser('annotate');s.add_argument('--experiment',type=Path,required=True);s.add_argument('--reviewer',required=True);s.add_argument('--resume',type=Path)
    s=sub.add_parser('evaluate');s.add_argument('--experiment',type=Path,required=True);s.add_argument('--labels',type=Path,required=True)
    a=p.parse_args();{'prepare':prepare,'annotate':annotate,'evaluate':evaluate}[a.command](a)


if __name__=='__main__':main()
