"""Silent diagnostic video: observed skeleton and optional lunge depth labels."""
import csv
from pathlib import Path
import cv2
from .wall_ball_overlay import ScorePanel, draw_skeleton, scoreboard, validate_rows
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
    for row in rows:
        for key in ('rep_id','start_frame','end_frame','bottom_frame'):
            row[key] = int(row[key])
    validate_rows(rows,len(pose.landmarks))
    panel = ScorePanel(width,height,title='SANDBAG LUNGE',subtitle='REAR-KNEE DEPTH',
        labels=dict(green='Sufficient',yellow='Borderline',red='Not trained',
                    Unverified='Unverified',Pending='Pending'),
        footer='Depth only - ground contact not certified')
    out_width,out_height = width,height
    writer = cv2.VideoWriter(str(output_video),cv2.VideoWriter_fourcc(*'mp4v'),pose.metadata['fps'],(out_width,out_height))
    if not writer.isOpened():raise RuntimeError('Could not open overlay video writer')
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        while True:
            ok,image = cap.read()
            if not ok:break
            if count>=len(pose.landmarks) or image.shape[:2]!=(height,width):
                raise ValueError('Decoded video/cache layout mismatch')
            state = scoreboard(rows,count)
            image = draw_skeleton(image,pose.landmarks[count],pose.detected[count],state['color'])
            canvas = panel.apply(image,state,count/pose.metadata['fps'],len(pose.landmarks)/pose.metadata['fps'])
            if count == (rows[0]['bottom_frame'] if rows else 0):
                ok,encoded = cv2.imencode('.png',canvas)
                if not ok:raise RuntimeError('Could not encode overlay preview')
                (output/'preview.png').write_bytes(encoded.tobytes())
            writer.write(canvas)
            count += 1
    finally:
        cap.release();writer.release()
    if count!=len(pose.landmarks):raise ValueError('Overlay did not decode all cached frames')
    write_json(output/'render_manifest.json',dict(video_sha256=file_hash(video),cache_sha256=file_hash(pose.cache_path),
        frame_count=count,output_sha256=file_hash(output_video),audio='not preserved',codec='mp4v',
        display_module='hyrox.exercises.wall_ball_overlay',
        count_event='Once per accepted rep at bottom_frame; offline finalized depth labels',
        final_counts=scoreboard(rows,count-1)['counts'],counts_are_full_valid_reps=False,
        limitation='Experimental depth label only; no fatigue or full-validity decision'))
    return output_video
