"""Save human ball templates, search region and target ROI without overwriting."""
import argparse
from pathlib import Path
import cv2
from hyrox.pose import file_hash
from hyrox.exports import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frame',type=int,required=True);p.add_argument('--annotator',required=True)
    p.add_argument('--start-frame',type=int,default=0);p.add_argument('--end-frame',type=int)
    p.add_argument('--target-not-visible',action='store_true')
    a=p.parse_args();c=cv2.VideoCapture(str(a.video));n=int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0<=a.frame<n:raise ValueError('Frame outside video')
    c.set(cv2.CAP_PROP_POS_FRAMES,a.frame);ok,im=c.read();c.release()
    if not ok:raise ValueError('Cannot decode frame')
    def select(title):
        box=list(map(int,cv2.selectROI(title,im,showCrosshair=True)));cv2.destroyAllWindows()
        if min(box[2:])<=0:raise ValueError('Annotation cancelled')
        return box
    ball=select('Select actual ball bounding box; ENTER confirms')
    search=select('Select full trajectory search area for this shot')
    target=dict(status='TARGET_NOT_VISIBLE',bbox=None,correct_target_verified=False)
    if not a.target_not_visible:target.update(status='VISIBLE_REGION',bbox=select('Select visible target; excludes inferred hidden area'))
    data=dict(video_sha256=file_hash(a.video),width=im.shape[1],height=im.shape[0],
        source='human_annotation',annotator=a.annotator,start_frame=a.start_frame,end_frame=a.end_frame or n,
        templates=[dict(frame=a.frame,bbox=ball)],search_roi=search,target=target)
    from hyrox.exercises.wall_ball_tracking import validate_annotations
    validate_annotations(data,im.shape[1],im.shape[0],n,data['video_sha256'])
    a.output.parent.mkdir(parents=True,exist_ok=True);write_json(a.output,data)


if __name__=='__main__':main()
