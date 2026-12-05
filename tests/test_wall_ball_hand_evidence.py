from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest

from hyrox.aqa.event_model import states_to_response
from hyrox.aqa.event_review import screen_events, case_fingerprint
from hyrox.aqa.wall_ball_hands import low_hands, check_assertion
from hyrox.exports import write_json
from hyrox.pose import file_hash
from review_wall_ball_arm_evidence import check_case, source_clock
from test_event_review import fixture_case


def simple_pose():
    names=[s+"_"+j for s in ("LEFT","RIGHT") for j in ("EYE","SHOULDER","WRIST","INDEX","PINKY","THUMB")]
    points=np.tile([.5,.65,0.,.9],(len(names),1))
    for side in ("LEFT","RIGHT"):
        points[names.index(side+"_EYE"),1]=.4
        points[names.index(side+"_SHOULDER"),1]=.6
    points[names.index("RIGHT_WRIST"),3]=.4
    return names,points


def test_one_visible_low_hand_only_withholds_the_bilateral_claim():
    names,points=simple_pose()
    evidence=low_hands(points,names,100,200,detected=True)
    assert evidence["low_sides"]==["LEFT"]
    assert evidence["sides"]["RIGHT"]["unavailable"]==["WRIST"]
    assert [check_assertion(s,evidence) for s in ("above_head","front","low","unclear")]==["unclear","front","low","unclear"]


@pytest.mark.parametrize("state",["off_image","missing_finger","low_visibility","low_eye_visibility","equal_to_margin","no_pose"])
def test_insufficient_hand_or_head_observations_do_not_invent_a_contradiction(state):
    names,p=simple_pose()
    i=names.index("LEFT_INDEX")
    if state=="off_image": p[i,0]=1.
    if state=="missing_finger": p[i,1]=np.nan
    if state=="low_visibility": p[i,3]=.69
    if state=="low_eye_visibility": p[names.index("RIGHT_EYE"),3]=.3
    if state=="equal_to_margin": p[i,1]=.42
    v=low_hands(p,names,100,200,detected=state!="no_pose")
    assert not v["low_sides"] and check_assertion("above_head",v)=="above_head"


@pytest.mark.parametrize("originally_withheld",[False,True])
def test_case_replay_preserves_raw_states_and_validates_image_and_protocol(tmp_path,monkeypatch,originally_withheld):
    names,p=simple_pose()
    pose=SimpleNamespace(detected=np.ones(180,dtype=bool),landmarks=np.repeat(p[None,:,:],180,axis=0),
                         metadata=dict(width=100,height=200,landmark_names=names))
    case=fixture_case()
    media=case["media"]
    media["review_frames"]={}
    frames=sorted(set(media["target_cells"].values())|set(media["reference_cells"].values()))
    states,receipts={},[]
    for i,f in enumerate(frames):
        image=tmp_path/f"{f}.jpg"
        image.write_bytes(str(f).encode())
        image_sha=file_hash(image)
        state=dict(arm_position="above_head" if i%5<2 else "front",body_position="bent",ball_relation="apparent_contact")
        bank=tmp_path/f"{f}.json"
        write_json(bank,dict(states=state,image_sha256=image_sha,protocol_sha256="fixed",status="parsed"))
        media["review_frames"][str(f)]=dict(path=str(image),sha256=image_sha)
        receipts.append(dict(frame=f,state_file=str(bank),image_sha256=image_sha,status="parsed"))
        states[str(f)]=state
    checked=screen_events(case["plan"],states_to_response(case,states),media)
    calls=[]
    if originally_withheld:
        def screen(*args):
            calls.append(True)
            return {"accepted":False,"errors":["original structural rejection"]} if len(calls)==1 else checked
        monkeypatch.setattr("review_wall_ball_arm_evidence.screen_events",screen)
    record=dict(case_id=case["case_id"],case_fingerprint=case_fingerprint(case),checked=checked)
    if originally_withheld:
        record["checked"]={"accepted":False,"errors":["original structural rejection"]}
    stored=dict(states=states,receipts=receipts)
    before=deepcopy(stored)
    value=check_case(case,record,stored,"fixed",pose,None)
    assert value["changed_frames"] and stored==before
    if originally_withheld:
        assert len(calls)==1 and value["reviewed"]==value["original"] and not value["reviewed"]["accepted"]
    assert all(r["reviewed_arm"]=="unclear" and r["original_pts_s"] is None for r in value["changed_frames"])
    with pytest.raises(ValueError,match="state changed"):
        check_case(case,record,stored,"different",pose,None)
    image.write_bytes(b"changed")
    with pytest.raises(ValueError,match="state changed"):
        check_case(case,record,stored,"fixed",pose,None)


def test_clip_without_source_map_and_replaced_parent_timing(tmp_path):
    case=fixture_case()
    assert source_clock(case,3) is None
    p=tmp_path/"clock.npz"
    np.savez(p,source_frames=[20,21,22],source_pts_s=[1.9,1.94,1.98])
    case["source_map"]=dict(video_sha256=case["media"]["source_sha256"],source_group_id=case["source_group_id"],
        source_frame_interval_half_open=[20,23],source_pts_sha256=file_hash(p),source_pts_map=str(p))
    frames,ts=source_clock(case,3)
    assert frames.tolist()==[20,21,22] and ts[1]==1.94
    np.savez(p,source_frames=[20,21,22],source_pts_s=[1.9,1.94,2.])
    with pytest.raises(ValueError,match="time map changed"): source_clock(case,3)
