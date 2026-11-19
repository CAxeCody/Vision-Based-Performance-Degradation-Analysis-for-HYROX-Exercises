"""Optional Phase 4A evidence export. Segmentation and shared outputs unchanged."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from hyrox.pose import get_pose, file_hash
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.exports import write_table, write_json
from hyrox.exercises.wall_ball_validity import assess, Evidence, SIDES


def figures(video, pose, rows, proxies, output):
    cap = cv2.VideoCapture(str(video))
    try:
        for row in rows:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            for ax, frame, title in zip(axes[0], [row['evidence_frame'], row['extension_frame']], ['Squat bottom', 'Extension candidate (not a throw/contact verdict)']):
                if frame is None:
                    ax.text(.1,.5,'No reliable evidence frame'); ax.axis('off'); continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode evidence frame {frame}')
                ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                for side, ids in SIDES.items():
                    color = 'cyan' if side=='left' else 'orange'
                    points = pose.landmarks[frame,list(ids),:2]*[pose.metadata['width'],pose.metadata['height']]
                    good = np.isfinite(points).all(1)&(pose.landmarks[frame,list(ids),3]>=.7)
                    ax.scatter(points[good,0],points[good,1],c=color,s=18,label=side)
                    for a,b in ((0,1),(1,2),(0,3),(3,4),(4,5)):
                        if good[a] and good[b]:ax.plot(points[[a,b],0],points[[a,b],1],color=color,lw=1)
                    if good[3] and good[4]:
                        ax.hlines(points[4,1],points[3,0]-30,points[3,0]+30,color=color,linestyle='--')
                ax.legend(fontsize=7);ax.set_title(f'{title}\nframe {frame}, {frame/pose.metadata["fps"]:.2f}s',fontsize=10);ax.axis('off')
            for side in SIDES:
                local=[p for p in proxies if p['side']==side and row['start_frame']<=p['frame_index']<row['end_frame']]
                t=[p['timestamp_s'] for p in local]
                axes[1,0].plot(t,[p['depth_torso'] for p in local],label=side)
                axes[1,1].plot(t,[p['knee_deg'] for p in local],label=f'{side} knee')
                axes[1,1].plot(t,[p['hip_deg'] for p in local],linestyle='--',label=f'{side} hip')
            axes[1,0].axhspan(-.05,.05,color='grey',alpha=.2,label='heuristic uncertainty band')
            axes[1,0].set_ylabel('(hip y - knee y) / torso length')
            axes[1,1].set_ylabel('Pixel-space angle (degrees)')
            for ax in axes[1]:
                ax.axvline(row['evidence_timestamp'],color='black',linestyle=':');ax.set_xlabel('Time (s)');ax.legend(fontsize=8);ax.grid(alpha=.2)
            fig.suptitle(f'Rep {row["rep_id"]}: {row["overall_validity"]} | {row["depth_proxy"]}\nRaw pose only; visibility >= 0.7; camera/anatomical depth and ball contact unverified',fontsize=11)
            fig.tight_layout();fig.savefig(output/f'rep_{row["rep_id"]}_evidence.png',dpi=140);plt.close(fig)
    finally:
        cap.release()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,default=Path('outputs/pose_cache'))
    parser.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_validity'))
    parser.add_argument('--view',choices=['unknown','poor','reviewed_side'],default='unknown')
    parser.add_argument('--reviews',type=Path,help='Optional attributed human check evidence JSON list')
    args=parser.parse_args()
    pose=get_pose(args.video,args.cache_dir)
    before=file_hash(pose.cache_path)
    analysis=analyze_pose(pose,'wall_ball')
    reviews={}
    if args.reviews:
        for item in json.loads(args.reviews.read_text(encoding='utf-8')):
            key=(item['rep_id'],item['check'])
            if key in reviews:raise ValueError('Duplicate review')
            reviews[key]=Evidence(**item['evidence'])
    rows,checks,proxies=assess(pose,analysis,view=args.view,reviews=reviews)
    output=export_analysis(analysis,pose,args.output_root)
    for name,data in [('validity.csv',rows),('validity_checks.csv',checks),('validity_pose_evidence.csv',proxies)]:
        if data:write_table(output/name,data,tuple(data[0]))
        else:write_json(output/(name+'.empty.json'),dict(rows=0,reason='No candidate repetitions'))
    write_json(output/'validity_manifest.json',dict(version='phase4a-1',view=args.view,
        required_checks=['squat_depth','extension','target_contact','rule_context'],
        calibrated_confidence=False,pose_source='raw_cache',minimum_visibility=.7,
        depth_median_window_s=.15,depth_proxy_margin_torso=.05,minimum_depth_coverage=.8,
        rules='Research framework; event/division rules require explicit review. No automatic competition certification.',
        review_records=[dict(rep_id=k[0],check=k[1],evidence=asdict(v)) for k,v in reviews.items()],
        cache_sha256=before,source_sha256=file_hash(Path(__file__).parent/'hyrox/exercises/wall_ball_validity.py')))
    figures(args.video,pose,rows,proxies,output)
    assert before==file_hash(pose.cache_path),'Raw cache changed'
    print(f'Output: {output}')
    for r in rows:print(f'Rep {r["rep_id"]}: {r["overall_validity"]}; {r["depth_proxy"]}; bottom={r["evidence_timestamp"]:.3f}s')


if __name__=='__main__':main()
