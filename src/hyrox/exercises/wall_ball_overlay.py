"""Offline upper-right depth scoreboard; consumes finalized evidence, not pose inference."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import uuid

import cv2
import numpy as np
from ..pose import file_hash, load_pose_cache
from ..exports import write_json

COLORS = {'green':'#34d399', 'yellow':'#fbbf24', 'red':'#fb7185',
          'Unverified':'#cbd5e1', 'Pending':'#cbd5e1'}
DISPLAY_LABELS = {'green':'Fully Valid','yellow':'Borderline Valid','red':'Invalid',
                  'Unverified':'Unverified','Pending':'Pending'}
SKELETON_EDGES = ((11,12),(11,23),(12,24),(23,24),(11,13),(13,15),(12,14),(14,16),
                  (23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(27,31),
                  (28,30),(30,32),(28,32))


def draw_skeleton(frame,landmarks,detected,color,min_visibility=.7):
    """Observed raw pose only. Missing/low-visibility endpoints break each bone."""
    image=frame.copy()
    if not detected:return image
    height,width=image.shape[:2]
    points={}
    for j in {0}|{j for edge in SKELETON_EDGES for j in edge}:
        x,y,_,visibility=landmarks[j]
        if np.isfinite([x,y,visibility]).all() and visibility>=min_visibility and 0<=x<1 and 0<=y<1:
            points[j]=(min(width-1,round(x*width)),min(height-1,round(y*height)))
    hex_color='#38bdf8' if color=='Pending' else COLORS[color]
    rgb=tuple(int(hex_color[i:i+2],16) for i in (1,3,5));bgr=rgb[::-1]
    thickness=max(2,round(min(width,height)/250))
    def bone(a,b):
        cv2.line(image,a,b,(15,23,35),thickness+3,cv2.LINE_AA)
        cv2.line(image,a,b,bgr,thickness,cv2.LINE_AA)
    for a,b in SKELETON_EDGES:
        if a in points and b in points:bone(points[a],points[b])
    if all(j in points for j in (0,11,12)):
        neck=tuple(round((a+b)/2) for a,b in zip(points[11],points[12]))
        bone(points[0],neck)  # display-only shoulder midpoint, not a new observation
    for point in points.values():
        cv2.circle(image,point,thickness+2,(15,23,35),-1,cv2.LINE_AA)
        cv2.circle(image,point,thickness+1,bgr,-1,cv2.LINE_AA)
        cv2.circle(image,point,max(1,thickness-1),(245,250,255),-1,cv2.LINE_AA)
    return image


def validate_rows(rows, n_frames):
    previous_end = 0
    ids = set()
    for r in rows:
        if any(type(r[k]) is not int for k in ('rep_id','start_frame','end_frame','bottom_frame')):
            raise ValueError('Integer Rep identity and frames required')
        if r['rep_id'] <= 0 or r['rep_id'] in ids:
            raise ValueError('Duplicate/invalid Rep ID')
        ids.add(r['rep_id'])
        if not previous_end <= r['start_frame'] <= r['bottom_frame'] < r['end_frame'] <= n_frames:
            raise ValueError('Invalid ordered half-open Rep boundaries')
        previous_end = r['end_frame']
        if r['depth_color'] not in {'green','yellow','red','Unverified'}:
            raise ValueError('Invalid final depth color')


def scoreboard(rows, frame):
    """Count each accepted rep once at its bottom; do not expose future colors."""
    if type(frame) is not int or frame < 0:raise ValueError('Invalid video frame')
    counted = [r for r in rows if r['bottom_frame'] <= frame]
    active = next((r for r in rows if r['start_frame'] <= frame < r['end_frame']),None)
    current = active or (counted[-1] if counted else None)
    pending = active is not None and frame < active['bottom_frame']
    return dict(rep_id=current['rep_id'] if current else None,total=len(rows),counted=len(counted),
        counts={k:sum(r['depth_color']==k for r in counted) for k in ('green','yellow','red','Unverified')},
        color='Pending' if pending or current is None else current['depth_color'],
        source='' if pending or current is None else current['depth_source'],
        is_active=active is not None)


def clock_text(seconds):
    ticks=int(math.floor(seconds*100+1e-6))
    minutes,ticks=divmod(ticks,6000);seconds,centis=divmod(ticks,100)
    return f'{minutes:02d}:{seconds:02d}.{centis:02d}'


class ScorePanel:
    """TrueType, supersampled text and translucent panel; video dimensions unchanged."""
    def __init__(self,width,height,font=None,*,title="WALL BALL",subtitle="SQUAT DEPTH",
                 labels=None,footer="Depth only - ball / target checked separately"):
        self.title,self.subtitle,self.footer=title,subtitle,footer
        self.labels=DISPLAY_LABELS if labels is None else labels
        from PIL import ImageFont
        candidates = [Path(font)] if font else [Path('C:/Windows/Fonts/arial.ttf'),
            Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
            Path('/System/Library/Fonts/Supplemental/Arial.ttf')]
        self.font_path=next((p for p in candidates if p.is_file()),None)
        if self.font_path is None:raise ValueError('TrueType font unavailable; supply --font')
        if min(width,height)<240:raise ValueError('Video too small for a readable panel (minimum dimension 240px)')
        self.width=min(max(round(width*.44),300),420,width-24,round((height-24)*360/374))
        self.height=round(self.width*374/360)
        self.x=width-self.width-12;self.y=12
        self.scale=self.width/360*2
        self.fonts={n:ImageFont.truetype(str(self.font_path),max(1,round(n*self.scale)))
                    for n in (10,11,12,13,14,17,29,32)}

    def apply(self,frame,state,timestamp,duration):
        from PIL import Image,ImageDraw
        scale=self.scale
        panel=Image.new('RGBA',(self.width*2,self.height*2),(0,0,0,0));draw=ImageDraw.Draw(panel)
        def box(coords,fill,radius=0,outline=None):
            draw.rounded_rectangle(tuple(round(v*scale) for v in coords),radius=round(radius*scale),
                                   fill=fill,outline=outline,width=max(1,round(scale)))
        def text(x,y,value,size=13,fill='#f8fafc'):
            draw.text((round(x*scale),round(y*scale)),str(value),font=self.fonts[size],fill=fill,anchor='lt')
        box((4,5,360,374),(0,0,0,95),18)
        box((0,0,356,369),(15,23,42,235),18,(75,89,112,230))
        box((18,20,24,36),'#38bdf8',3)
        text(34,19,self.title,17)
        text(34,43,self.subtitle,11,'#a8b9cf')
        text(20,73,'TIME',12,'#a8b9cf');text(191,73,'REP',12,'#a8b9cf')
        text(20,94,clock_text(timestamp),29)
        rep=f"{state['rep_id']:02d}" if state['rep_id'] is not None else '--'
        text(191,94,rep,32)
        text(255,106,f"/ {state['total']:02d}",17,'#a8b9cf')
        box((20,141,336,142),(77,92,115,190))
        for i,color in enumerate(('green','yellow','red')):
            x=20+i*108
            box((x,157,x+100,239),(28,40,60,245),10)
            box((x+11,169,x+16,181),COLORS[color],2)
            words=self.labels[color].upper().split()
            text(x+24,165,words[0],10,COLORS[color])
            if len(words)>1:text(x+24,178,words[1],10,COLORS[color])
            text(x+12,201,f"{state['counts'][color]:02d}",32,COLORS[color])
        color=state['color'];tint=COLORS[color]
        text(20,253,'CURRENT DEPTH',11,'#a8b9cf')
        box((20,276,27,289),tint,3);text(36,274,self.labels[color],17,tint)
        text(20,309,f"Counted {state['counted']:02d} / {state['total']:02d}     Unverified {state['counts']['Unverified']:02d}",13)
        text(20,337,self.footer,10,'#a8b9cf')
        box((20,358,336,361),(55,68,88,230),1)
        progress=max(0,min(1,timestamp/duration)) if duration>0 else 0
        if progress:box((20,358,20+316*progress,361),'#38bdf8',1)
        panel=panel.resize((self.width,self.height),Image.Resampling.LANCZOS)
        image=frame.copy();roi=image[self.y:self.y+self.height,self.x:self.x+self.width]
        background=Image.fromarray(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)).convert('RGBA')
        result=Image.alpha_composite(background,panel).convert('RGB')
        image[self.y:self.y+self.height,self.x:self.x+self.width]=cv2.cvtColor(np.asarray(result),cv2.COLOR_RGB2BGR)
        return image


def render_video(video,assessment_dir,output_root,*,font=None,ffmpeg=None):
    video,assessment_dir=Path(video),Path(assessment_dir)
    manifest_path=assessment_dir/'assessment_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    source_hash=file_hash(video)
    if source_hash!=manifest['video_sha256']:raise ValueError('Assessment/video hash mismatch')
    cache=Path(manifest['raw_cache_path'])
    if file_hash(cache)!=manifest['raw_cache_sha256']:raise ValueError('Assessment/cache hash mismatch')
    pose=load_pose_cache(cache);meta=pose.metadata
    if meta['source_sha256']!=source_hash:raise ValueError('Cache/video mismatch')
    validity=assessment_dir/'validity.csv'
    if validity.exists():
        with validity.open(newline='',encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
    elif (assessment_dir/'validity.csv.empty.json').exists():rows=[]
    else:raise ValueError('Assessment missing validity table')
    for r in rows:
        if r['video_id']!=source_hash[:16] or r['run_id']!=manifest['run_id']:
            raise ValueError('Validity row identity mismatch')
        for k in ('rep_id','start_frame','end_frame','bottom_frame'):r[k]=int(r[k])
    validate_rows(rows,len(pose.landmarks))
    panel=ScorePanel(meta['width'],meta['height'],font)
    encoder=shutil.which(str(ffmpeg)) if ffmpeg else shutil.which('ffmpeg')
    if ffmpeg and encoder is None:raise ValueError('Requested FFmpeg executable unavailable')
    run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output=Path(output_root)/source_hash[:16]/run;output.mkdir(parents=True,exist_ok=False)
    final=output/'annotated.mp4';intermediate=output/'silent_overlay.mp4' if encoder else final
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():cap.release();raise ValueError('Cannot decode video')
    if abs(cap.get(cv2.CAP_PROP_FPS)-meta['fps'])>1e-4:
        cap.release();raise ValueError('Video/cache FPS mismatch')
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],(meta['width'],meta['height']))
    if not writer.isOpened():cap.release();writer.release();raise RuntimeError('MP4 encoder unavailable')
    index=0;previews=[]
    preview_frames={r['bottom_frame']:r['rep_id'] for r in rows}
    preview_frames[len(pose.landmarks)-1]='final'
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            if index>=len(pose.landmarks) or image.shape[:2]!=(meta['height'],meta['width']):
                raise ValueError('Video/cache frame layout mismatch')
            state=scoreboard(rows,index)
            image=draw_skeleton(image,pose.landmarks[index],pose.detected[index],state['color'])
            result=panel.apply(image,state,index/meta['fps'],len(pose.landmarks)/meta['fps'])
            writer.write(result)
            if index in preview_frames:
                name='preview_'+str(preview_frames[index])+'.png'
                encoded_ok,encoded=cv2.imencode('.png',result)
                if not encoded_ok:raise RuntimeError('PNG encoder unavailable')
                with (output/name).open('xb') as stream:stream.write(encoded.tobytes())
                previews.append(name)
            index+=1
    finally:
        writer.release();cap.release()
    if index!=len(pose.landmarks):raise ValueError('Video/cache decoded frame count mismatch')
    if encoder:
        command=[encoder,'-nostdin','-n','-loglevel','error','-i',str(intermediate),'-i',str(video),
            '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','fast','-crf','18',
            '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-t',str(index/meta['fps']),'-movflags','+faststart',str(final)]
        result=subprocess.run(command,capture_output=True,text=True)
        (output/'encoding.log').write_text(result.stderr,encoding='utf8')
        if result.returncode:raise RuntimeError('FFmpeg failed; silent render retained; see encoding.log')
    check=cv2.VideoCapture(str(final));decoded=0
    try:
        if abs(check.get(cv2.CAP_PROP_FPS)-meta['fps'])>1e-3:raise ValueError('Output FPS mismatch')
        while True:
            ok,image=check.read()
            if not ok:break
            if image.shape[:2]!=(meta['height'],meta['width']):raise ValueError('Output dimensions changed')
            decoded+=1
    finally:check.release()
    if decoded!=index:raise ValueError('Encoded video lost frames')
    write_json(output/'render_manifest.json',dict(video=str(video.resolve()),video_sha256=source_hash,
        assessment_dir=str(assessment_dir.resolve()),assessment_sha256=file_hash(manifest_path),
        validity_sha256=file_hash(validity) if validity.exists() else None,
        output=str(final.resolve()),output_sha256=file_hash(final),fps=meta['fps'],frames=index,
        width=meta['width'],height=meta['height'],font=str(panel.font_path),
        count_event='Once per accepted rep at bottom_frame; offline finalized depth labels',
        final_counts=scoreboard(rows,index-1)['counts'],label_field='depth_color; human corrections already resolved',
        yellow='Acceptable but borderline depth',counts_are_full_valid_reps=False,
        display_labels=DISPLAY_LABELS,source_label_visible=False,
        skeleton=dict(source='Raw cached MediaPipe image landmarks',min_visibility=.7,
            missing_bones='Not drawn',color='Current resolved depth; pending cyan',
            neck='Display-only midpoint of visible shoulders'),
        audio='Original first audio stream copied via AAC if present' if encoder else 'Silent analysis copy; FFmpeg unavailable',
        codec='H.264' if encoder else 'MPEG-4 Part 2',previews=previews,
        limitation='Offline CFR frame/fps timing; excludes rejected segmentation candidates; no ball-target certification'))
    return final
