"""Independent, human-label-only ball evaluation; no production imports/mutation."""
import math
import cv2
import numpy as np

STRATA = {
    'held_bottom_candidate':[56,58,60,106,110,114,160,164,168],
    'rising_occlusion_candidate':[62,65,68,116,119,122,170,173,176],
    'fast_flight_candidate':[71,74,77,125,128,131,179,182,185],
    'target_proximity_candidate':[80,83,86,135,138,141,190,193,196],
    'descending_candidate':[89,92,95,144,147,150,199,202,205],
    'catch_occlusion_candidate':[98,101,104,153,156,159,207,210,212]}


def selected_frames():
    return sorted([dict(frame=f,stratum=k,split='development' if f<=104 else 'audit_test')
                   for k,frames in STRATA.items() for f in frames],key=lambda r:r['frame'])


def valid_box(box,width,height):
    return (box is not None and len(box)==4 and all(math.isfinite(v) for v in box)
            and box[0]>=0 and box[1]>=0 and box[2]>0 and box[3]>0
            and box[0]+box[2]<=width and box[1]+box[3]<=height)


def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);right=min(a[0]+a[2],b[0]+b[2]);bottom=min(a[1]+a[3],b[1]+b[3])
    inter=max(0,right-x)*max(0,bottom-y)
    return inter/(a[2]*a[3]+b[2]*b[3]-inter)


def validate_labels(labels,manifest):
    if labels.get('source')!='human_annotation' or not labels.get('reviewer','').strip():
        raise ValueError('Independent attributed human annotations required')
    if labels.get('video_sha256')!=manifest['video_sha256'] or labels.get('manifest_sha256')!=manifest['manifest_sha256']:
        raise ValueError('Label/video/experiment identity mismatch')
    expected={r['frame'] for r in manifest['frames']};seen=set()
    for r in labels['labels']:
        f=r['frame'];state=r['state']
        if type(f) is not int or f not in expected or f in seen:raise ValueError('Invalid/duplicate label frame')
        seen.add(f)
        if state not in {'visible','partial','not_visible','uncertain'}:raise ValueError('Invalid visibility label')
        if state in {'visible','partial'}:
            if not valid_box(r['bbox'],manifest['width'],manifest['height']):raise ValueError('Invalid human box')
        elif r.get('bbox') is not None:raise ValueError('Uncertain/invisible labels must not invent boxes')
    if seen!=expected:raise ValueError('Complete all selected frames before formal evaluation')


def metrics(labels,predictions,threshold=.5):
    """Single target, max one candidate/frame. Bad localization is FP AND FN.

    Uncertain labels are excluded. not_visible is a negative image-detection
    label, not proof the physical ball is absent. No confidence filtering here.
    """
    tp=fp=fn=positives=negative=covered=excluded=0;errors=[];matched=[]
    for r in labels:
        if r['state']=='uncertain':excluded+=1;continue
        pred=predictions[r['frame']]
        if r['state']=='not_visible':
            negative+=1;fp+=int(pred is not None);continue
        positives+=1
        if pred is None:fn+=1;continue
        covered+=1
        gt=r['bbox'];error=math.hypot(pred[0]+pred[2]/2-gt[0]-gt[2]/2,pred[1]+pred[3]/2-gt[1]-gt[3]/2)
        errors.append(error)
        if iou(pred,gt)>=threshold:tp+=1;matched.append(error)
        else:fp+=1;fn+=1
    return dict(tp=tp,fp=fp,fn=fn,positive_frames=positives,negative_frames=negative,excluded_uncertain=excluded,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/positives if positives else None,
                tracking_coverage=covered/positives if positives else None,
                center_error_px=float(np.mean(errors)) if errors else None,
                matched_center_error_px=float(np.mean(matched)) if matched else None)


def shape_motion(image,previous,roi):
    """Frozen exploratory dark/round/moving contour detector; no trained weights."""
    x,y,w,h=roi;gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);crop=gray[y:y+h,x:x+w]
    mask=cv2.inRange(crop,0,65)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    motion=cv2.absdiff(gray,previous)[y:y+h,x:x+w] if previous is not None else np.zeros_like(crop)
    candidates=[]
    for c in contours:
        bx,by,bw,bh=cv2.boundingRect(c);area=cv2.contourArea(c);perimeter=cv2.arcLength(c,True)
        circularity=4*math.pi*area/perimeter**2 if perimeter else 0
        moving=float((motion[by:by+bh,bx:bx+bw]>20).mean())
        if 40<=bw<=95 and 40<=bh<=100 and .65<=bw/bh<=1.4 and circularity>=.55 and moving>=.02:
            candidates.append((circularity,(bx+x,by+y,bw,bh)))
    candidates.sort(reverse=True)
    if not candidates or len(candidates)>1 and candidates[0][0]-candidates[1][0]<.04:return None
    return list(candidates[0][1])


def run_alternatives(images,annotation):
    """Freeze initialization at frame55 (development), no test-label updates."""
    t=next(t for t in annotation['templates'] if t['frame']==55)
    results={k:[] for k in ['csrt','shape_motion']};tracker=cv2.TrackerCSRT_create()
    tracker.init(images[55],tuple(t['bbox']))
    for f,image in enumerate(images):
        box=None
        if f>55:
            ok,b=tracker.update(image)
            if ok and valid_box(b,image.shape[1],image.shape[0]):box=list(map(float,b))
        results['csrt'].append(box)
        prev=cv2.cvtColor(images[f-1],cv2.COLOR_BGR2GRAY) if f else None
        results['shape_motion'].append(shape_motion(image,prev,annotation['search_roi']) if f>=56 else None)
    return results
