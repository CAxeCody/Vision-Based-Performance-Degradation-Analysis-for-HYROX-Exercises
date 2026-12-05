"""Optional coaching replay overlay; reuse depth panel, suppress known bad poses."""
from pathlib import Path
import shutil
import subprocess

from ..feedback.io import read_json, read_csv
from ..pose import load_pose_cache, file_hash
from ..exports import write_json
from ..exercises.wall_ball_overlay import ScorePanel, scoreboard, draw_skeleton, validate_rows


def display_rows(rows, detection_errors):
    """Display-only abstention; never mutate the underlying validity table."""
    result=[]
    for row in rows:
        r=dict(row)
        for k in ('rep_id','start_frame','end_frame','bottom_frame'):r[k]=int(r[k])
        if r['rep_id'] in detection_errors:r.update(depth_color='Unverified',depth_source='detection_error')
        result.append(r)
    if not set(detection_errors) <= {r['rep_id'] for r in result}:
        raise ValueError('Unknown detection-error Rep ID')
    return result


def render(video, validity_dir, output, *, detection_errors=(), ffmpeg=None):
    import cv2
    video,validity_dir,output=Path(video),Path(validity_dir),Path(output)
    meta=read_json(validity_dir/'assessment_manifest.json')
    if file_hash(video)!=meta['video_sha256'] or file_hash(meta['raw_cache_path'])!=meta['raw_cache_sha256']:
        raise ValueError('Overlay source identity mismatch')
    pose=load_pose_cache(meta['raw_cache_path']);info=pose.metadata
    if info['source_sha256']!=meta['video_sha256']:raise ValueError('Overlay cache/video mismatch')
    original=read_csv(validity_dir/'validity.csv') if (validity_dir/'validity.csv').is_file() else []
    if any(r['run_id']!=meta['run_id'] or r['video_id']!=meta['video_sha256'][:16] for r in original):
        raise ValueError('Overlay validity identity mismatch')
    rows=display_rows(original,detection_errors);validate_rows(rows,len(pose.landmarks))
    encoder=shutil.which(str(ffmpeg)) if ffmpeg else shutil.which('ffmpeg')
    if ffmpeg and encoder is None:raise ValueError('Requested encoder unavailable')
    output.mkdir(parents=True,exist_ok=False)
    intermediate=output/('silent_overlay.mp4' if encoder else 'annotated.mp4')
    final=output/'annotated.mp4'
    cap=cv2.VideoCapture(str(video));writer=None;index=0
    if not cap.isOpened():cap.release();raise ValueError('Cannot decode video')
    panel=ScorePanel(info['width'],info['height'])
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-info['fps'])>1e-4:raise ValueError('Overlay timebase mismatch')
        writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],(info['width'],info['height']))
        if not writer.isOpened():raise RuntimeError('Overlay encoder unavailable')
        while True:
            ok,frame=cap.read()
            if not ok:break
            if index>=len(pose.landmarks) or frame.shape[:2]!=(info['height'],info['width']):
                raise ValueError('Overlay decoded layout mismatch')
            state=scoreboard(rows,index)
            bad=any(r['rep_id'] in detection_errors and r['start_frame']<=index<r['end_frame'] for r in rows)
            if not bad:frame=draw_skeleton(frame,pose.landmarks[index],pose.detected[index],state['color'])
            frame=panel.apply(frame,state,index/info['fps'],len(pose.landmarks)/info['fps'])
            if bad:
                y=min(info['height']-55,panel.y+panel.height+10)
                cv2.rectangle(frame,(12,y),(info['width']-12,y+42),(18,23,30),-1)
                cv2.putText(frame,'DETECTION ERROR - no technique judgment',(20,y+28),
                    cv2.FONT_HERSHEY_SIMPLEX,min(.6,(info['width']-40)/950),(255,220,160),1,cv2.LINE_AA)
            writer.write(frame);index+=1
    finally:
        cap.release()
        if writer is not None:writer.release()
    if index!=len(pose.landmarks):raise ValueError('Incomplete overlay decode')
    if encoder:
        result=subprocess.run([encoder,'-nostdin','-n','-loglevel','error','-i',str(intermediate),'-i',str(video),
            '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
            '-c:a','aac','-t',str(index/info['fps']),'-movflags','+faststart',str(final)],capture_output=True,text=True)
        (output/'encoding.log').write_text(result.stderr,encoding='utf8')
        if result.returncode:raise RuntimeError('Overlay transcoding failed; intermediate retained')
    check=cv2.VideoCapture(str(final));count=0
    try:
        while check.read()[0]:count+=1
    finally:check.release()
    if count!=index:raise ValueError('Encoded frame count mismatch')
    write_json(output/'manifest.json',dict(source_sha256=meta['video_sha256'],output_sha256=file_hash(final),
        frames=index,fps=info['fps'],detection_error_rep_ids=sorted(detection_errors),
        counts=scoreboard(rows,index-1)['counts'],display_is_depth_only=True,
        original_validity_unchanged=True,codec='H.264' if encoder else 'MPEG-4 Part 2',
        audio='Original first audio stream, if present' if encoder else 'Silent; optional FFmpeg not supplied'))
    return final
