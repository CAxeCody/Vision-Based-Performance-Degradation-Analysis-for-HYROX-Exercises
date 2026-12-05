"""Matched source windows with sparse/dense samples and frame-accurate review images."""
from pathlib import Path
import math
import numpy as np

from ..pose import file_hash
from ..exports import write_json
from .event_review import context_windows, validate_media


def sample_frames(window, anchors=(), *, density='sparse',fps=30.):
    a,b=window['start_frame'],window['end_frame']
    if density not in ('sparse','dense'):raise ValueError('Unknown sampling density')
    sparse=set(np.linspace(a,b-1,min(8,b-a)).round().astype(int).tolist())
    sparse.update(f for f in anchors if type(f) is int and a<=f<b)
    if density=='sparse':return sorted(sparse)
    count=min(40,max(16,math.ceil((b-a)/fps*10)))
    dense=set(np.linspace(a,b-1,min(count,b-a)).round().astype(int).tolist())
    # Dense includes every sparse frame; the interval itself is unchanged.
    return sorted(dense|sparse)


def export_event_media(video,assessment,plans,output,*,pre_s=1.5,post_s=.15):
    import cv2
    video,output=Path(video),Path(output)
    if file_hash(video)!=assessment['source_sha256']:raise ValueError('Video/assessment mismatch')
    records={r['rep_id']:r for r in assessment['records']}
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('Cannot decode video')
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    if abs(fps-assessment['fps'])>1e-4:cap.release();raise ValueError('FPS mismatch')
    output.mkdir(parents=True,exist_ok=False)
    pool=output/'frames';pool.mkdir()
    wanted=set();specs=[]
    for plan in plans:
        if any(rid not in records for rid in (plan['rep_id'],plan['reference_rep_id'])):
            raise ValueError('Unknown event-review rep')
        if any(not records[rid]['eligible'] for rid in (plan['rep_id'],plan['reference_rep_id'])):
            raise ValueError('Event review requires eligible target and reference')
        windows=context_windows(plan,n,pre_s=pre_s,post_s=post_s)
        for density in ('sparse','dense'):
            spec=dict(rep_id=plan['rep_id'],reference_rep_id=plan['reference_rep_id'],windows=windows,
                      source_sha256=assessment['source_sha256'],density=density)
            for role,rid in [('target',plan['rep_id']),('reference',plan['reference_rep_id'])]:
                r=records[rid]
                anchors=[r['start_frame'],r['bottom_frame'],r['extension_frame'],r.get('flexion_proxy_frame')]
                spec[role+'_frames']=sample_frames(windows[role],anchors,density=density,fps=fps)
                wanted.update(range(windows[role]['start_frame'],windows[role]['end_frame']))
            specs.append(spec)
    images={};timestamps={};frame_paths={};hashes={}
    try:
        # Decode sequentially to preserve frame indices and presentation timestamps.
        for index in range(n):
            ok,im=cap.read()
            if not ok:break
            if index not in wanted:continue
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not np.isfinite(t) or t<0:raise ValueError('Invalid decoded PTS')
            timestamps[str(index)]=float(t)
            path=pool/f'f{index:06d}.jpg'
            # Frames retain aspect ratio and all body/ball pixels. No invented frames.
            review=im if im.shape[0]<=720 else cv2.resize(im,(round(im.shape[1]*720/im.shape[0]),720))
            ok,buf=cv2.imencode('.jpg',review,[cv2.IMWRITE_JPEG_QUALITY,92])
            if not ok:raise ValueError('Frame encoding failed')
            with path.open('xb') as f:f.write(buf.tobytes())
            frame_paths[str(index)]=str(path.resolve());hashes[str(index)]=file_hash(path)
            images[index]=review
    finally:cap.release()
    if wanted-set(images):raise ValueError('Selected frames were not decoded')
    # Independently check local timestamp increments; do not silently assume CFR.
    ordered=sorted(wanted)
    for a,b in zip(ordered,ordered[1:]):
        dt=timestamps[str(b)]-timestamps[str(a)]
        if dt<=0 or abs(dt-(b-a)/fps)>.002:
            raise ValueError('Source timestamp discontinuity: no frame/FPS substitution')
    outputs=[]
    for spec in specs:
        folder=output/f'R{spec["rep_id"]:03d}_{spec["density"]}';folder.mkdir()
        relevant={f for role in ('target','reference') for f in range(spec['windows'][role]['start_frame'],spec['windows'][role]['end_frame'])}
        spec['frame_timestamps_s']={str(f):timestamps[str(f)] for f in sorted(relevant)}
        spec['review_frames']={str(f):dict(path=frame_paths[str(f)],sha256=hashes[str(f)]) for f in sorted(relevant)}
        for role in ('target','reference'):
            frames=spec[role+'_frames'];cells={f'{role[0].upper()}{i:02d}':f for i,f in enumerate(frames,1)}
            spec[role+'_cells']=cells;tiles=[]
            for cell,f in cells.items():
                im=images[f];width=180;height=round(im.shape[0]*width/im.shape[1])
                tile=cv2.resize(im,(width,height))
                tile=cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT,value=(18,23,30))
                cv2.putText(tile,cell,(6,22),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),2,cv2.LINE_AA)
                tiles.append(tile)
            page_size=len(tiles) if spec['density']=='sparse' else 12
            pages=[]
            for offset in range(0,len(tiles),page_size):
                group=list(tiles[offset:offset+page_size])
                while len(group)%4:group.append(np.zeros_like(group[0]))
                sheet=np.concatenate([np.concatenate(group[i:i+4],axis=1) for i in range(0,len(group),4)])
                path=folder/f'{role}_{offset//page_size+1}.jpg'
                ok,buf=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
                if not ok:raise ValueError('Sheet encoding failed')
                with path.open('xb') as stream:stream.write(buf.tobytes())
                pages.append(dict(path=str(path.resolve()),sha256=file_hash(path),cells=list(cells)[offset:offset+page_size]))
            spec[role+'_pages']=pages
            # Current v2 transport is reused without changing its prompt or parser.
            if spec['density']=='sparse':
                spec[role+'_model_image']=pages[0]['path'];spec[role+'_model_sha256']=pages[0]['sha256']
            spec[role+'_image']=pages[0]['path']
        spec.update(sampling_uses_human_event_labels=False,context_parameters=dict(pre_s=pre_s,post_s=post_s),
            raw_video_used_for_review=str(video.resolve()),source_pts_checked=True)
        plan=next(p for p in plans if p['rep_id']==spec['rep_id'])
        validate_media(dict(plan,source_sha256=assessment['source_sha256']),spec)
        write_json(folder/'media.json',spec);outputs.append(spec)
    write_json(output/'manifest.json',dict(video_sha256=assessment['source_sha256'],
        windows_and_frames_frozen=True,specs=[dict(rep_id=s['rep_id'],density=s['density'],
          target_frames=s['target_frames'],reference_frames=s['reference_frames']) for s in outputs],
        segmentation_changed=False,expert_labels_used=False))
    return outputs
