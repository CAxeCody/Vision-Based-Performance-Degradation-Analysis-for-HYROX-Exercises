import numpy as np
import pytest
from hyrox.exercises.wall_ball_tracking import detect,trajectory,contact_evidence,validate_annotations,box_distance


def fixture():
    rng=np.random.default_rng(2)
    t=rng.integers(0,255,(12,12),dtype=np.uint8)
    im=np.full((80,100,3),127,dtype=np.uint8);im[20:32,30:42]=t[:,:,None]
    a=dict(start_frame=0,end_frame=3,search_roi=[0,0,100,80])
    return t,im,a


def test_match_and_reject_jump():
    t,im,_=fixture();r,_=detect(im,[t],[0,0,100,80]);assert r[0]==(30,20,12,12)
    assert detect(im,[t],[0,0,100,80],last=(99,79),max_step=10)[0] is None


def test_ambiguous_false_detections():
    t,im,_=fixture();im[50:62,70:82]=t[:,:,None]
    assert detect(im,[t],[0,0,100,80])[1]=='AMBIGUOUS_MATCH'
    assert detect(im,[np.zeros_like(t)],[0,0,100,80])[0] is None


def test_missing_no_extrapolation_and_no_direction_across_gap():
    t,im,a=fixture();blank=np.full_like(im,127)
    rows=trajectory([im,blank,im],[t],a,30,[dict(rep_id=1,start_frame=0,end_frame=3)])
    assert rows[1]['missing_detection'] and rows[1]['center_x'] is None
    assert rows[1]['ball_visibility']=='UNKNOWN'
    assert rows[2]['direction']=='UNKNOWN' and rows[2]['track_segment']!=rows[0]['track_segment']


@pytest.mark.parametrize('target,expected',[
    (dict(status='TARGET_NOT_VISIBLE',bbox=None),'Unverified'),
    (dict(status='CANDIDATE_REGION',bbox=[30,20,12,12]),'Possible Contact'),
    (dict(status='VISIBLE_REGION',bbox=[80,60,10,10]),'No Visible Contact')])
def test_contact_states_never_certify(target,expected):
    t,im,a=fixture();reps=[dict(rep_id=1,start_frame=0,end_frame=3)]
    rows=trajectory([im]*3,[t],a,30,reps)
    summary,events,reviews=contact_evidence(rows,reps,target)
    assert summary[0]['contact_evidence']==expected
    assert reviews[1,'target_contact'].status=='Unverified'


def test_lost_ball_not_miss():
    t,im,a=fixture();reps=[dict(rep_id=1,start_frame=0,end_frame=3)]
    rows=trajectory([im,np.full_like(im,127),im],[t],a,30,reps)
    s,_,_=contact_evidence(rows,reps,dict(status='VISIBLE_REGION',bbox=[80,60,10,10]))
    assert s[0]['contact_evidence']=='Unverified'


def test_prior_rep_flight_not_assigned_to_next_throw():
    t,im,a=fixture();reps=[dict(rep_id=1,start_frame=0,end_frame=3,contact_start_frame=2)]
    rows=trajectory([im,im,np.full_like(im,127)],[t],a,30,reps)
    s,e,_=contact_evidence(rows,reps,dict(status='VISIBLE_REGION',bbox=[30,20,12,12]))
    assert not e and s[0]['contact_evidence']=='Unverified'


def test_video_identity_and_invisible_roi():
    a=dict(video_sha256='a',width=100,height=80,source='human',annotator='x',start_frame=0,end_frame=3,
        search_roi=[0,0,100,80],templates=[dict(frame=0,bbox=[30,20,12,12])],target=dict(status='TARGET_NOT_VISIBLE',bbox=None))
    validate_annotations(a,100,80,3,'a')
    with pytest.raises(ValueError):validate_annotations(a,100,80,3,'wrong')
    a['target']['bbox']=[1,1,10,10]
    with pytest.raises(ValueError):validate_annotations(a,100,80,3,'a')
    assert box_distance((0,0,10,10),(5,5,10,10))==0
