"""Exact-frame paired source sheets and clips; no synthesized or interpolated images."""
from pathlib import Path
import numpy as np

from ..pose import file_hash


def export_pairs(video, assessment, plans, output):
    import cv2
    video, output = Path(video), Path(output)
    if file_hash(video) != assessment['source_sha256']:
        raise ValueError('Visual evidence/video mismatch')
    output.mkdir(parents=True, exist_ok=False)
    records = {r['rep_id']: r for r in assessment['records']}
    pairs, wanted = [], set()
    for plan in plans:
        item = dict(rep_id=plan['rep_id'], reference_rep_id=plan['reference_rep_id'])
        for role, rid in (('target',plan['rep_id']),('reference',plan['reference_rep_id'])):
            r=records[rid]
            # Chronological context + exact events, with more samples before flexion.
            points=set(np.linspace(r['start_frame'],r['end_frame']-1,8).astype(int).tolist())
            points.update((r['bottom_frame'],r['extension_frame']))
            crossing=r['flexion_proxy_frame']
            if crossing is not None:
                points.update(np.linspace(r['start_frame'],crossing,4).astype(int).tolist())
            frames=sorted(points)
            item[role+'_frames']=frames
            wanted.update(frames)
        pairs.append(item)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release();raise ValueError('Cannot decode original video')
    fps=assessment['fps']
    images={};index=0
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>1e-4:
            raise ValueError('Media FPS differs from pose timebase')
        while True:
            ok, frame=cap.read()
            if not ok:break
            if index in wanted:images[index]=frame
            index+=1
    finally:cap.release()
    if wanted-set(images):raise ValueError('Requested evidence frames were not decoded')
    for item in pairs:
        for role in ('target','reference'):
            rid=item['rep_id'] if role=='target' else item['reference_rep_id']
            frames=item[role+'_frames']
            tiles=[];model_tiles=[];cell_map={}
            for cell_index,f in enumerate(frames,1):
                frame=images[f];width=200;height=round(frame.shape[0]*width/frame.shape[1])
                tile=cv2.resize(frame,(width,height))
                tile=cv2.copyMakeBorder(tile,36,0,0,0,cv2.BORDER_CONSTANT,value=(18,23,30))
                model_tile=tile.copy()
                cell=f'{"T" if role=="target" else "R"}{cell_index:02d}'
                cell_map[cell]=f
                cv2.putText(model_tile,cell,(5,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
                model_tiles.append(model_tile)
                cv2.putText(tile,f'{role[:3].upper()} R{rid} f{f}',(5,14),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'{f/fps:.2f} s',(5,29),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles)%4:
                tiles.append(np.zeros_like(tiles[0]));model_tiles.append(np.zeros_like(model_tiles[0]))
            sheet=np.concatenate([np.concatenate(tiles[i:i+4],axis=1) for i in range(0,len(tiles),4)])
            path=output/f'R{item["rep_id"]:03d}_{role}.jpg'
            ok,encoded=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise ValueError('Cannot encode evidence sheet')
            with path.open('xb') as stream:stream.write(encoded.tobytes())
            item[role+'_image']=str(path.resolve())
            item[role+'_sha256']=file_hash(path)
            model_sheet=np.concatenate([np.concatenate(model_tiles[i:i+4],axis=1) for i in range(0,len(model_tiles),4)])
            model_path=output/f'R{item["rep_id"]:03d}_{role}_visual_only.jpg'
            ok,encoded=cv2.imencode('.jpg',model_sheet,[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise ValueError('Cannot encode visual-only evidence sheet')
            with model_path.open('xb') as stream:stream.write(encoded.tobytes())
            item[role+'_model_image']=str(model_path.resolve())
            item[role+'_model_sha256']=file_hash(model_path)
            item[role+'_cells']=cell_map
    return pairs
