from types import SimpleNamespace
import numpy as np
import pytest
from hyrox.exercises.wall_ball_validity import (
    Evidence, overall, CHECKS, BallObservation, TargetRegion, PossibleContact, pose_proxies, assess)


def reviewed(status):
    return Evidence(status,'Reviewed full relevant phase',2,'human_review','test reviewer')


@pytest.mark.parametrize('states,expected',[
    (['Valid']*4,'Valid'),(['Valid','Valid','Unverified','Valid'],'Unverified'),
    (['No Rep','Unverified','Unverified','Unverified'],'No Rep'),(['Unverified']*4,'Unverified')])
def test_tri_state(states,expected):
    assert overall(dict(zip(CHECKS,map(reviewed,states))))==expected


def test_no_proxy_certification():
    with pytest.raises(ValueError):Evidence('Valid','Wrist raised',2)
    with pytest.raises(ValueError):overall({'squat_depth':reviewed('Valid')})
    assert PossibleContact(2,'ball','target',True,True).evidence().status=='Unverified'


def scene():
    lm=np.full((8,33,4),np.nan)
    for ids in [(11,13,15,23,25,27),(12,14,16,24,26,28)]:
        for j,xy in zip(ids,[(.3,.2),(.4,.1),(.5,.05),(.3,.7),(.5,.6),(.5,.9)]):
            lm[:,j]=[*xy,0.,.99]
    pose=SimpleNamespace(landmarks=lm,detected=np.ones(8,dtype=bool),metadata={'width':400,'height':200,'fps':30})
    analysis=SimpleNamespace(video_id='v',run_id='r',repetitions=[dict(rep_id=1,start_frame=0,end_frame=8)],
        exercise_result=SimpleNamespace(supplements=[SimpleNamespace(filename='wall_ball_repetitions.csv',rows=[dict(rep_id=1,bottom_frame=2)])]))
    return pose,analysis


@pytest.mark.parametrize('view',['unknown','poor','reviewed_side'])
def test_depth_proxy_is_not_3d_validity(view):
    pose,analysis=scene();before=pose.landmarks.copy()
    rows,checks,_=assess(pose,analysis,view=view)
    assert rows[0]['depth_proxy']=='HIP_CENTER_BELOW_KNEE_2D'
    assert rows[0]['overall_validity']=='Unverified'
    assert all(c['status']=='Unverified' for c in checks)
    assert np.array_equal(before,pose.landmarks,equal_nan=True)


def test_missing_and_visibility():
    pose,analysis=scene();pose.landmarks[:,23,3]=.1;pose.landmarks[:,24,:]=np.nan
    row=assess(pose,analysis)[0][0]
    assert row['depth_proxy']=='INSUFFICIENT_OBSERVATIONS'
    assert row['overall_validity']=='Unverified'
    assert row['extension_frame'] is None
    assert np.isnan(row['left_depth_torso'])


def test_side_disagreement():
    pose,analysis=scene();pose.landmarks[:,24,1]=.4
    assert assess(pose,analysis)[0][0]['depth_proxy']=='BORDERLINE_OR_SIDE_DISAGREEMENT'


def test_detected_and_offscreen():
    pose,_=scene();pose.detected[:]=False
    assert all(not r['depth_available'] for r in pose_proxies(pose))
    pose.detected[:]=True;pose.landmarks[:,[23,24],0]=2
    assert all(not r['depth_available'] for r in pose_proxies(pose))


def test_review_join_and_half_open_bounds():
    pose,a=scene()
    reviews={(1,k):reviewed('Valid') for k in CHECKS}
    assert assess(pose,a,reviews=reviews)[0][0]['overall_validity']=='Valid'
    reviews[1,'target_contact']=reviewed('No Rep')
    assert assess(pose,a,reviews=reviews)[0][0]['overall_validity']=='No Rep'
    reviews[1,'target_contact']=Evidence('No Rep','Missed target',8,'human_review','reviewer')
    with pytest.raises(ValueError):assess(pose,a,reviews=reviews)
    with pytest.raises(ValueError):assess(pose,a,reviews={(2,'extension'):reviewed('Valid')})


def test_future_tracking_contract():
    assert BallObservation(0,0,'b',None,None,False,None).center_px is None
    with pytest.raises(ValueError):BallObservation(0,0,'b',(1,2),3,False,.9)
    with pytest.raises(ValueError):TargetRegion('t',((0,0),(1,1)),0,8)
    assert not TargetRegion('t',((0,0),(1,0),(1,1)),0,8).division_verified
