"""Silent diagnostic video: observed skeleton and optional lunge depth labels."""
import csv
from pathlib import Path
import cv2
import numpy as np
from .wall_ball_overlay import ScorePanel, draw_skeleton, scoreboard, validate_rows
from ..pose import file_hash
from ..exports import write_json


def feedback_lines(aqa, frame):
    """Only completed intervals can expose full-cycle AQA measurements."""
    finished = [r for r in aqa['records'] if r['end_frame']<=frame]
    if not finished:
        return ['LUNGE AQA | experimental', 'Awaiting a complete observed cycle']
    row = finished[-1]
    lines = ['LUNGE AQA | experimental',f"Rep {row['rep_id']:02d} | {row['leading_leg']} front"]
    if not row['eligible']:
        return lines+['Insufficient reviewed pose evidence']
    metrics = row['metrics']
    lines.append(f"Ascent {metrics['ascent_s']['value']:.2f}s | cycle {metrics['duration_s']['value']:.2f}s")
    findings = [f for f in aqa['findings'] if f['rep_id']==row['rep_id']]
    flagged = [f['metric'].replace('_s','').replace('_deg','').replace('_',' ') for f in findings if f['status']=='review']
    if flagged: lines.append('Review: '+', '.join(flagged[:2]))
    elif any(f['status']=='within_reference_band' for f in findings):lines.append('Within same-leg reference band')
    elif any(f['status']=='reference' for f in findings):lines.append('Reference cycle | not a quality label')
    else:lines.append('Not enough same-leg reference reps')
    return lines


def render(video,pose,output,*,aqa=None):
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
    if aqa is not None and (aqa['video_id']!=pose.metadata['source_sha256'][:16]
            or [r['rep_id'] for r in aqa['records']]!=[r['rep_id'] for r in rows]
            or any(a['run_id']!=aqa['run_id'] or any(a[k]!=b[k] for k in ('start_frame','end_frame','bottom_frame'))
                   for a,b in zip(rows,aqa['records']))):
        raise ValueError('AQA/video/assessment identity mismatch')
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
            if aqa is not None:
                from PIL import Image, ImageDraw, ImageFont
                rgb = Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)).convert('RGBA')
                layer = Image.new('RGBA',rgb.size,(0,0,0,0));draw = ImageDraw.Draw(layer)
                size = max(10,round(min(width,height)*.021))
                font = ImageFont.truetype(str(panel.font_path),size)
                lines = feedback_lines(aqa,count)
                # Wrap long feedback to fit; no timing/metric feedback before end_frame.
                wrapped=[]
                for text in lines:
                    current=''
                    for word in text.split():
                        candidate=(current+' '+word).strip()
                        if current and draw.textbbox((0,0),candidate,font=font)[2]>width-48:
                            wrapped.append(current);current=word
                        else:current=candidate
                    wrapped.append(current)
                box_height=len(wrapped)*(size+7)+18
                top=height-box_height-12
                draw.rounded_rectangle((12,top,width-12,height-12),radius=8,fill=(15,23,42,230))
                for i,line in enumerate(wrapped):draw.text((24,top+9+i*(size+7)),line,font=font,fill='#f8fafc')
                canvas = cv2.cvtColor(np.asarray(Image.alpha_composite(rgb,layer).convert('RGB')),cv2.COLOR_RGB2BGR)
            preview_frame = min(len(pose.landmarks)-1,rows[0]['end_frame']) if aqa is not None and rows else rows[0]['bottom_frame'] if rows else 0
            if count == preview_frame:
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
        aqa_feedback=aqa is not None,aqa_metric_release='end_frame; offline review, not streaming inference',
        limitation='Experimental depth label only; no fatigue or full-validity decision'))
    return output_video
