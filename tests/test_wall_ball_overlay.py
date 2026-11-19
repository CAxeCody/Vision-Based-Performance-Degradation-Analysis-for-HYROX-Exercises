"""Time/Rep/count semantics and real encoder round trip; no accuracy claims."""
import csv,json
from pathlib import Path
import cv2
import numpy as np
import pytest
from hyrox.pose import file_hash
from hyrox.exercises.wall_ball_overlay import scoreboard,validate_rows,clock_text,ScorePanel,render_video
from hyrox.exercises.wall_ball_overlay import draw_skeleton


def test_skeleton_keeps_raw_pose_and_does_not_draw_low_visibility_or_missing():
    frame=np.zeros((300,400,3),dtype=np.uint8)
    landmarks=np.full((33,4),np.nan)
    landmarks[23]=[.2,.2,0,.99];landmarks[25]=[.8,.8,0,.99]
    before=landmarks.copy()
    result=draw_skeleton(frame,landmarks,True,'yellow')
    assert result[150,200].any() and not frame.any()
    assert np.array_equal(before,landmarks,equal_nan=True)
    landmarks[25,3]=.1
    result=draw_skeleton(frame,landmarks,True,'yellow')
    assert not result[150,200].any()  # bone cannot bridge an invisible endpoint
    assert not draw_skeleton(frame,landmarks,False,'red').any()


def test_skeleton_rejects_off_image_points():
    frame=np.zeros((300,400,3),dtype=np.uint8);landmarks=np.full((33,4),np.nan)
    landmarks[23]=[1.2,.2,0,.99]
    assert not draw_skeleton(frame,landmarks,True,'green').any()


def reps():
    return [dict(rep_id=i+1,start_frame=i*10+2,end_frame=i*10+10,bottom_frame=i*10+5,
                 depth_color=c,depth_source='human_review') for i,c in enumerate(('green','yellow','red','Unverified'))]


def test_count_once_at_bottom_and_never_show_future_color():
    rows=reps();validate_rows(rows,40)
    before=scoreboard(rows,0)
    assert before['counted']==0 and before['rep_id'] is None
    assert scoreboard(rows,4)['color']=='Pending' and scoreboard(rows,4)['counted']==0
    assert scoreboard(rows,5)['counts']['green']==1
    for f in range(6,15):assert scoreboard(rows,f)['counted']==1
    assert scoreboard(rows,14)['rep_id']==2 and scoreboard(rows,14)['color']=='Pending'
    assert scoreboard(rows,15)['counts']['yellow']==1
    assert scoreboard(rows,35)['counts']==dict(green=1,yellow=1,red=1,Unverified=1)
    assert scoreboard(rows,39)['counts']==scoreboard(rows,40)['counts']
    assert not scoreboard(rows,10)['is_active']  # end is exclusive


def test_uses_resolved_color_and_keeps_unknown_out_of_yellow():
    rows=reps();rows[0].update(depth_model_color='red',depth_color='yellow')
    state=scoreboard(rows,39)
    assert state['counts']==dict(green=0,yellow=2,red=1,Unverified=1)
    assert state['counted']==sum(state['counts'].values())
    assert scoreboard([],100)['counted']==0


@pytest.mark.parametrize('seconds,value',[(0,'00:00.00'),(12.2,'00:12.20'),(59.999,'00:59.99'),(60,'01:00.00'),(86.57,'01:26.57')])
def test_readable_video_clock(seconds,value):assert clock_text(seconds)==value


@pytest.mark.parametrize('edit',[
    lambda r:r[0].update(bottom_frame=10),lambda r:r[1].update(start_frame=9),
    lambda r:r[1].update(rep_id=1),lambda r:r[0].update(depth_color='valid')])
def test_inconsistent_assessments_rejected(edit):
    rows=reps();edit(rows)
    with pytest.raises(ValueError):validate_rows(rows,40)


def test_panel_in_upper_right_and_outside_pixels_unchanged():
    pytest.importorskip('PIL')
    try:panel=ScorePanel(592,1280)
    except ValueError:pytest.skip('Optional local TrueType font unavailable')
    frame=np.full((1280,592,3),170,np.uint8)
    out=panel.apply(frame,scoreboard(reps(),15),.5,2.)
    assert out.shape==frame.shape
    assert np.array_equal(out[panel.y+panel.height:],frame[panel.y+panel.height:])
    assert np.array_equal(out[:,:panel.x],frame[:,:panel.x])
    assert np.all(frame==170) and not np.array_equal(out,frame)


def test_encoded_video_identity_frame_count_and_nonoverwrite(tmp_path):
    pytest.importorskip('PIL')
    try:ScorePanel(320,480)
    except ValueError:pytest.skip('Optional local TrueType font unavailable')
    video=tmp_path/'source.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(320,480))
    assert writer.isOpened()
    for i in range(8):writer.write(np.full((480,320,3),i*20,dtype=np.uint8))
    writer.release()
    video_hash=file_hash(video)
    cache=tmp_path/'pose.npz'
    meta=dict(width=320,height=480,fps=30.,decoded_frames=8,source_sha256=video_hash)
    np.savez_compressed(cache,landmarks=np.full((8,33,4),np.nan),detected=np.zeros(8,dtype=bool),metadata=json.dumps(meta))
    run=tmp_path/'assessment';run.mkdir()
    manifest=dict(video_sha256=video_hash,raw_cache_path=str(cache),raw_cache_sha256=file_hash(cache),run_id='test')
    (run/'assessment_manifest.json').write_text(json.dumps(manifest))
    row=dict(rep_id=1,start_frame=2,end_frame=8,bottom_frame=4,depth_color='yellow',depth_source='human_review',video_id=video_hash[:16],run_id='test')
    with (run/'validity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    first=render_video(video,run,tmp_path/'renders')
    digest=file_hash(first)
    second=render_video(video,run,tmp_path/'renders')
    assert first!=second and file_hash(first)==digest and file_hash(video)==video_hash
    result=json.loads((first.parent/'render_manifest.json').read_text())
    assert result['frames']==8 and result['final_counts']['yellow']==1
    assert not result['counts_are_full_valid_reps'] and (first.parent/'preview_1.png').exists()
    manifest['video_sha256']='0'*64
    (run/'assessment_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='hash mismatch'):render_video(video,run,tmp_path/'renders')
