"""Silent diagnostic video: observed skeleton and optional lunge depth labels."""
import csv
from pathlib import Path
import cv2
import numpy as np
from ..pose import file_hash
from ..exports import write_json


def render(video,pose,output):
    video,output = Path(video),Path(output)
    if file_hash(video)!=pose.metadata['source_sha256']:
        raise ValueError('Overlay video/cache identity mismatch')
    with (output/'lunge_depth_assessment.csv').open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    output_video = output/'annotated.mp4'
    if output_video.exists():raise FileExistsError(output_video)
    width,height = pose.metadata['width'],pose.metadata['height']
    out_width,out_height = max(720,width),height+120
    out_width += out_width%2;out_height += out_height%2
    writer = cv2.VideoWriter(str(output_video),cv2.VideoWriter_fourcc(*'mp4v'),pose.metadata['fps'],(out_width,out_height))
    if not writer.isOpened():raise RuntimeError('Could not open overlay video writer')
    cap = cv2.VideoCapture(str(video))
    colors = dict(red=(40,40,230),yellow=(0,210,255),green=(30,200,50),Unverified=(190,190,190))
    count = 0
    try:
        while True:
            ok,image = cap.read()
            if not ok:break
            if count>=len(pose.landmarks) or image.shape[:2]!=(height,width):
                raise ValueError('Decoded video/cache layout mismatch')
            active = next((r for r in rows if int(r['start_frame'])<=count<int(r['end_frame'])),None)
            color = colors[active['depth_color']] if active else colors['Unverified']
            for ids in ((11,23,25,27),(12,24,26,28)):
                points = []
                for j in ids:
                    x,y,_,v = pose.landmarks[count,j]
                    point = (round(x*width),round(y*height)) if pose.detected[count] and np.isfinite([x,y,v]).all() and v>=.5 and 0<=x<1 and 0<=y<1 else None
                    points.append(point)
                    if point is not None:cv2.circle(image,point,4,color,-1)
                for a,b in zip(points,points[1:]):
                    if a is not None and b is not None:cv2.line(image,a,b,color,2)
            canvas = np.zeros((out_height,out_width,3),np.uint8)
            canvas[:height,:width] = image
            lines = [f'Time {count/pose.metadata["fps"]:.2f}s | Rep '+(active['rep_id'] if active else '-'),
                     'Lunge depth: '+(active['depth_color'] if active else 'between accepted cycles'),
                     (active['reason'] if active else 'Missing detections may exist; candidate count is not ground truth'),
                     'Projected depth only | Overall validity unverified | Silent diagnostic video']
            for i,line in enumerate(lines):
                cv2.putText(canvas,line,(8,height+22+i*27),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
            writer.write(canvas)
            count += 1
    finally:
        cap.release();writer.release()
    if count!=len(pose.landmarks):raise ValueError('Overlay did not decode all cached frames')
    write_json(output/'render_manifest.json',dict(video_sha256=file_hash(video),cache_sha256=file_hash(pose.cache_path),
        frame_count=count,output_sha256=file_hash(output_video),audio='not preserved',codec='mp4v',
        limitation='Experimental depth label only; no fatigue or full-validity decision'))
    return output_video
