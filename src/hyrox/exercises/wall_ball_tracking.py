"""Offline image-template baseline. Scores are not calibrated probabilities."""
import math
import cv2
import numpy as np
from .wall_ball_validity import Evidence


def validate_annotations(a, width, height, frames, source_hash):
    if a['video_sha256'] != source_hash or a['width'] != width or a['height'] != height:
        raise ValueError('Annotation/video identity mismatch')
    if not a.get('source') or not a.get('annotator'):
        raise ValueError('Annotation provenance required')
    for region in [a['search_roi']] + [t['bbox'] for t in a['templates']]:
        if len(region)!=4 or not all(type(v) is int for v in region):raise ValueError('Integer xywh required')
        x,y,w,h=region
        if min(x,y)<0 or min(w,h)<=0 or x+w>width or y+h>height:raise ValueError('Invalid ROI')
    for t in a['templates']:
        if not 0<=t['frame']<frames:raise ValueError('Template outside video')
    target=a['target']
    if target['status'] not in {'TARGET_NOT_VISIBLE','CANDIDATE_REGION','VISIBLE_REGION'}:raise ValueError('Invalid target state')
    if not 0<=a['start_frame']<a['end_frame']<=frames:raise ValueError('Invalid shot interval')
    if target['status']=='TARGET_NOT_VISIBLE':
        if target.get('bbox') is not None:raise ValueError('Invisible target cannot have invented coordinates')
    else:
        x,y,w,h=target['bbox']
        if min(x,y)<0 or min(w,h)<=0 or x+w>width or y+h>height:raise ValueError('Invalid target box')


def detect(image, templates, roi, last=None, max_step=70., threshold=.60):
    """Image matching plus ambiguity/continuity rejection; never extrapolate."""
    x,y,w,h=roi
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)[y:y+h,x:x+w]
    candidates=[]
    for template in templates:
        th,tw=template.shape
        if np.std(template)<1:continue
        if th>h or tw>w:continue
        response=cv2.matchTemplate(gray,template,cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _,score,_,loc=cv2.minMaxLoc(response)
            bx,by=loc[0]+x,loc[1]+y
            center=np.array([bx+tw/2,by+th/2])
            candidates.append((float(score),(bx,by,tw,th),center))
            lx,ly=loc;response[max(0,ly-th//2):ly+th//2+1,max(0,lx-tw//2):lx+tw//2+1]=-1
    candidates.sort(key=lambda c:c[0],reverse=True)
    if not candidates or candidates[0][0]<threshold:return None,'LOW_IMAGE_MATCH'
    score,box,center=candidates[0]
    rivals=[c for c in candidates[1:] if np.linalg.norm(c[2]-center)>max(box[2:])*.75]
    if rivals and score-rivals[0][0]<.04:return None,'AMBIGUOUS_MATCH'
    if last is not None and np.linalg.norm(center-np.array(last))>max_step:return None,'IMPLAUSIBLE_DISPLACEMENT'
    return (box,score),'IMAGE_MATCH'


def trajectory(images, templates, annotation, fps, reps):
    rows=[];previous=None;last=None;missed=0;segment=0
    for f,image in enumerate(images):
        inside=annotation['start_frame']<=f<annotation['end_frame']
        result,reason=detect(image,templates,annotation['search_roi'],last=last) if inside else (None,'OUTSIDE_ANNOTATED_SHOT')
        row=dict(frame_index=f,timestamp_s=f/fps,rep_id=next((r['rep_id'] for r in reps if r['start_frame']<=f<r['end_frame']),None),
                 center_x=None,center_y=None,bbox_x=None,bbox_y=None,bbox_w=None,bbox_h=None,
                 tracking_confidence=None,ball_visibility='UNKNOWN',missing_detection=True,direction='UNKNOWN',
                 dx_px=None,dy_px=None,track_segment=None,source='unavailable',reason=reason)
        if result is not None:
            (x,y,w,h),score=result;center=(x+w/2,y+h/2)
            if previous is None:segment+=1
            dx,dy=(center[0]-previous[0],center[1]-previous[1]) if previous is not None else (None,None)
            row.update(center_x=center[0],center_y=center[1],bbox_x=x,bbox_y=y,bbox_w=w,bbox_h=h,
                       tracking_confidence=score,ball_visibility='DETECTED_CANDIDATE',missing_detection=False,
                       direction='UNKNOWN' if dy is None else ('UP' if dy < -2 else 'DOWN' if dy>2 else 'NEAR_STATIONARY'),
                       dx_px=dx,dy_px=dy,track_segment=segment,source='image_template_match')
            previous=last=center;missed=0
        else:
            previous=None;missed+=1
            if missed>=3:last=None
        rows.append(row)
    return rows


def box_distance(ball, target):
    x,y,w,h=ball;tx,ty,tw,th=target
    return math.hypot(max(tx-x-w,x-tx-tw,0),max(ty-y-h,y-ty-th,0))


def contact_evidence(rows, reps, target):
    summaries=[];events=[];reviews={}
    for rep in reps:
        local=[r for r in rows if r['rep_id']==rep['rep_id']]
        found=[r for r in local if not r['missing_detection']]
        near=[]
        phase=[r for r in local if r['frame_index']>=rep.get('contact_start_frame',rep['start_frame'])]
        phase_found=[r for r in phase if not r['missing_detection']]
        if target['status']!='TARGET_NOT_VISIBLE':
            near=[r for r in phase_found if box_distance(tuple(r['bbox_'+k] for k in ('x','y','w','h')),target['bbox'])<=15]
        if target['status']=='TARGET_NOT_VISIBLE':status,reason='Unverified','TARGET_NOT_VISIBLE'
        elif near:status,reason='Possible Contact','2D proximity/overlap only; side view and collision unverified'
        elif len(phase_found)==len(phase) and phase:status,reason='No Visible Contact','No proximity in accepted detections; not proof of Miss'
        else:status,reason='Unverified','Incomplete track; absence of visible contact is not a Miss'
        # Group adjacent near frames; do not join across missing detections.
        groups=[]
        for r in near:
            if not groups or r['frame_index']!=groups[-1][-1]['frame_index']+1:groups.append([])
            groups[-1].append(r)
        for group in groups:
            directions={r['direction'] for r in group}
            events.append(dict(rep_id=rep['rep_id'],start_frame=group[0]['frame_index'],end_frame=group[-1]['frame_index']+1,
                start_s=group[0]['timestamp_s'],last_evidence_s=group[-1]['timestamp_s'],evidence='Possible Contact',
                vertical_reversal='UP' in directions and 'DOWN' in directions,
                reason='Gravity also causes vertical reversal; neither reversal nor overlap proves impact'))
        frame=near[0]['frame_index'] if near else None
        reviews[rep['rep_id'],'target_contact']=Evidence(reason=f'{status}: {reason}',frame=frame,source='ball_track_proxy')
        summaries.append(dict(rep_id=rep['rep_id'],contact_evidence=status,reason=reason,target_status=target['status'],
            frames=len(local),detected_frames=len(found),candidate_coverage=len(found)/len(local) if local else 0,
            possible_event_count=len(groups),first_evidence_frame=frame,confirmed_contact=False))
    return summaries,events,reviews
