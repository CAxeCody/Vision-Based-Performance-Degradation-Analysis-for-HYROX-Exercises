"""Synthetic timing truth and file/protocol isolation, not real coaching accuracy."""
import copy
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from hyrox.exports import write_csv, write_table, write_json
from hyrox.schemas import FRAME_FIELDS, REP_FIELDS
from hyrox.exercises.wall_ball import FRAME_EXTRA_FIELDS, REP_EXTRA_FIELDS
from hyrox.feedback.io import load_run, assert_unchanged
from hyrox.feedback.wall_ball import Config, build_evidence, velocity, peak_event, template_feedback, summarize
from hyrox.feedback.protocol import build_requests as build_versioned_requests, audit_response, digest
from functools import partial
# These regressions retain the historical v1 wire format. V2 has its own tests.
build_requests = partial(build_versioned_requests, protocol="legacy_v1")
from run_wall_ball_feedback import run_feedback


def synthetic_run(root, nreps=6):
    """Known 0.20s relative speed-peak delay. No actual human motion claim."""
    root.mkdir()
    fps=30.
    identity=dict(schema_version="1.0",exercise="wall_ball",video_id="synthetic",run_id="fixture")
    frames,extras,reps,subs=[],[],[],[]
    for i in range(nreps*90):
        t=(i%90)/fps
        knee=40+135/(1+np.exp(-(t-1.0)/.06)) if t>=.5 else 175-270*t
        hip=45+130/(1+np.exp(-(t-1.0)/.06))
        wrist=-.2+1.2/(1+np.exp(-(t-1.2)/.06))
        f=dict.fromkeys(FRAME_FIELDS,"")
        f.update(identity,frame_index=i,timestamp_s=i/fps,selected_side="left",pose_detected=1,
                 knee_raw_deg=knee,knee_filled_deg=knee,knee_smoothed_deg=knee,knee_interpolated=0)
        for side in ("left","right"):f.update({f"{side}_knee_deg":knee,f"{side}_hip_deg":hip})
        frames.append(f)
        e=dict.fromkeys(FRAME_EXTRA_FIELDS,0.)
        e.update(identity,frame_index=i,timestamp_s=i/fps,selected_side="left")
        for side in ("left","right"):
            e[f"{side}_wrist_height_torso"]=wrist
            for joint in ("shoulder","wrist","hip","knee","ankle"):e[f"{side}_{joint}_visibility"]=1.
        extras.append(e)
    for i in range(nreps):
        start=i*90
        r=dict.fromkeys(REP_FIELDS,0.)
        r.update(identity,rep_id=i+1,start_frame=start,end_frame=start+90,start_s=start/fps,
                 end_s=(start+90)/fps,duration_s=3.,boundary_source="synthetic_fixture",complete=1,
                 validity="unverified",selected_side="left",knee_valid_fraction=1.,hip_valid_fraction=1.)
        reps.append(r)
        s=dict.fromkeys(REP_EXTRA_FIELDS,0.)
        s.update(identity,rep_id=i+1,bottom_frame=start+15,extension_frame=start+48,
                 descent_s=.5,ascent_s=1.1,recovery_s=1.4,events_interpolated=0,
                 feature_reliability="OK",target_hit="NOT_CHECKED",depth_observation="UNVERIFIED")
        subs.append(s)
    write_csv(root/'frames.csv',frames,'frames');write_csv(root/'repetitions.csv',reps,'repetitions')
    write_table(root/'wall_ball_frames.csv',extras,FRAME_EXTRA_FIELDS)
    write_table(root/'wall_ball_repetitions.csv',subs,REP_EXTRA_FIELDS)
    write_json(root/'manifest.json',dict(identity,pose_variant="raw",raw_pose_metadata=dict(fps=fps,
               decoded_frames=len(frames),width=64,height=96,source_sha256="0"*64)))
    return root


def test_known_temporal_lag_and_raw_input_immutability(tmp_path):
    run=load_run(synthetic_run(tmp_path/'input'))
    evidence,curves=build_evidence(run,view_reviewed=True)
    assert len(evidence['repetitions'])==6
    for r in evidence['repetitions']:
        assert r['wrist_minus_knee_peak_s']==pytest.approx(.2,abs=1/30)
        assert r['wrist_minus_hip_peak_s']==pytest.approx(.2,abs=1/30)
        assert r['quality_status']=='not_scored'
        assert r['start_frame']<=r['events']['wrist']['frame']<r['end_frame']
    assert evidence['trends']['duration_s']['relative_change_percent']==0
    assert_unchanged(run)


@pytest.mark.parametrize('change',['view','exclusion','interpolated','missing','low_visibility'])
def test_abstention_and_no_silent_gap_fill(tmp_path,change):
    run=load_run(synthetic_run(tmp_path/'input',1))
    kwargs=dict(view_reviewed=True)
    if change=='view':kwargs['view_reviewed']=False
    if change=='exclusion':kwargs['exclusions']={1:'known wrong-person pose'}
    if change=='interpolated':run['rep_extras'][1]['events_interpolated']='1'
    if change in ('missing','low_visibility'):
        for row in run['extras'][25:45]:
            row['left_wrist_height_torso']='' if change=='missing' else row['left_wrist_height_torso']
            row['left_wrist_visibility']='0.1' if change=='low_visibility' else '1.0'
    evidence,curves=build_evidence(run,**kwargs)
    r=evidence['repetitions'][0]
    assert r['wrist_minus_knee_peak_s'] is None
    assert r['events']['wrist']['frame'] is None
    assert template_feedback(evidence)[0]['status']=='abstain'
    if change in ('missing','low_visibility'):
        assert all(r['wrist_raw'] is None and r['wrist_velocity'] is None for r in curves[25:45])


def test_no_cross_gap_or_neighbor_rep_information(tmp_path):
    run=load_run(synthetic_run(tmp_path/'input',2))
    before,_=build_evidence(run,view_reviewed=True)
    for row in run['frames'][90:]:
        row['left_knee_deg']='0'
    after,_=build_evidence(run,view_reviewed=True)
    assert before['repetitions'][0]==after['repetitions'][0]
    values=np.r_[np.arange(30.),np.full(10,np.nan),np.arange(30.)+100]
    speed=velocity(values,30,.17)
    assert np.isnan(speed[27:43]).all()


@pytest.mark.parametrize('kind',['constant','edge','broad','multiple'])
def test_ambiguous_peaks_are_not_precise_timestamps(kind):
    derivative=np.zeros(90)
    if kind=='edge': derivative[:4]=10
    if kind=='broad': derivative[20:40]=10
    if kind=='multiple': derivative[[20,50]]=10
    result=peak_event(np.arange(90),derivative,0,90,30,5,Config())
    assert result['status']=='unavailable' and result['timestamp_s'] is None


def test_event_timing_offset_invariance_is_not_viewpoint_correction(tmp_path):
    run=load_run(synthetic_run(tmp_path/'input',1))
    a,_=build_evidence(run,view_reviewed=True)
    for row in run['frames']:row['left_knee_deg']=str(float(row['left_knee_deg'])+2)
    b,_=build_evidence(run,view_reviewed=True)
    assert a['repetitions'][0]['wrist_minus_knee_peak_s']==b['repetitions'][0]['wrist_minus_knee_peak_s']


@pytest.mark.parametrize('corruption',['run','fps','join','boundaries','side'])
def test_invalid_frozen_inputs_rejected(tmp_path,corruption):
    root=synthetic_run(tmp_path/'input',1)
    if corruption in ('run','fps'):
        path=root/'manifest.json';d=json.loads(path.read_text())
        if corruption=='run': d['run_id']='other'
        else:d['raw_pose_metadata']['fps']=60
        path.write_text(json.dumps(d))
    else:
        import csv
        name='wall_ball_repetitions.csv' if corruption=='join' else 'repetitions.csv'
        path=root/name;rows=list(csv.DictReader(path.open()))
        rows[0][{'join':'rep_id','boundaries':'end_frame','side':'selected_side'}[corruption]]={'join':'2','boundaries':'10','side':'right'}[corruption]
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with pytest.raises(ValueError):load_run(root)


def test_frozen_requests_equal_visual_context_no_label_leakage(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    media=[dict(rep_id=1,clip='media/a.mp4',start_frame=0,end_frame=90)]
    requests=build_requests(ev,media)
    b,c=requests['video_only'],requests['video_plus_evidence']
    assert b['media']==c['media'] and b['repetitions']==c['repetitions']
    assert b['evidence'] is None and c['evidence'] is not None
    assert not any(k in json.dumps(requests) for k in ('depth_color','depth_score','human_color'))
    assert all(digest({k:v for k,v in r.items() if k!='request_sha256'})==r['request_sha256'] for r in requests.values())
    assert build_requests(ev)['video_only']['status']=='blocked_missing_video'


def response_fixture(request):
    return dict(request_sha256=request['request_sha256'],model='synthetic-audit-fixture',provider='test-only',claims=[
        dict(rep_id=1,status='observation',evidence_frame=30,metric='duration_s',value=3.,observation='Synthetic duration.',
             suggestion='Review the sequence.',uncertainty='Not expert ground truth.',source_ids=['CF_WALL_BALL'])])


@pytest.mark.parametrize('bad',['frame','rep','value','source','missing','nan','abstain','unavailable'])
def test_response_audit_rejects_fabrications_without_claiming_expert_accuracy(tmp_path,bad):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev)['evidence_only'];resp=response_fixture(req)
    if bad=='frame':resp['claims'][0]['evidence_frame']=90
    if bad=='rep':resp['claims'][0]['rep_id']=999
    if bad=='value':resp['claims'][0]['value']=7
    if bad=='source':resp['claims'][0]['source_ids']=['invented']
    if bad=='missing':resp['claims'][0]['uncertainty']=''
    if bad=='nan':resp['claims'][0]['value']=float('nan')
    if bad=='abstain':resp['claims'][0]['status']='abstain'
    if bad=='unavailable':
        ev['repetitions'][0]['timing_eligible']=False
        req=build_requests(ev)['evidence_only'];resp['request_sha256']=req['request_sha256']
    result=audit_response(resp,req,ev)
    assert result['mechanical_checks_passed']==0
    assert result['expert_correctness'] is None


def test_empty_response_does_not_score_as_success_and_mismatch_fails(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev)['evidence_only'];resp=response_fixture(req);resp['claims']=[]
    result=audit_response(resp,req,ev)
    assert result['mechanical_checks_passed']==0 and result['missing_rep_ids']==[1]
    resp['request_sha256']='wrong'
    with pytest.raises(ValueError):audit_response(resp,req,ev)


def test_real_cli_no_cache_no_network_no_shared_mutation_and_unique_runs(tmp_path,monkeypatch):
    import socket
    monkeypatch.setattr(socket,'create_connection',lambda *a,**k:pytest.fail('Network is forbidden'))
    root=synthetic_run(tmp_path/'input',1);source=load_run(root)
    a=run_feedback(root,tmp_path/'out',view_reviewed=True)
    b=run_feedback(root,tmp_path/'out',view_reviewed=True)
    assert a!=b and (a/'report.html').exists()
    manifest=json.loads((a/'feedback_manifest.json').read_text())
    assert manifest['llm_execution']=='not_run' and manifest['mediapipe_run'] is False
    assert (a/'factual_review_blank.csv').exists()
    assert_unchanged(source)
    with pytest.raises(ValueError):run_feedback(root,root/'out')


def test_exclusion_provenance_and_zero_reps(tmp_path):
    root=synthetic_run(tmp_path/'input',1)
    doc=tmp_path/'review.json'
    doc.write_text(json.dumps(dict(video_sha256='wrong',run_id='fixture',exclusions=[])))
    with pytest.raises(ValueError):run_feedback(root,tmp_path/'out',exclusions_path=doc)
    run=load_run(root);run['reps']=[];run['rep_extras']={}
    ev,curves=build_evidence(run)
    assert ev['repetitions']==[] and curves==[] and ev['trends']['duration_s']['n']==0


def test_relative_change_not_used_for_signed_lags():
    rows=[dict(rep_id=i+1,timing_eligible=True,duration_s=2+i*.1,ascent_fraction=.3,
               wrist_minus_knee_peak_s=(i-3)*.01,wrist_minus_hip_peak_s=None) for i in range(8)]
    result=summarize(rows)
    assert result['duration_s']['relative_change_percent']>0
    assert result['wrist_minus_knee_peak_s']['relative_change_percent'] is None


def test_modified_evidence_rejected_even_with_matching_response_id(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev)['evidence_only'];resp=response_fixture(req)
    ev['repetitions'][0]['duration_s']=9
    with pytest.raises(ValueError,match='Evidence'):audit_response(resp,req,ev)


def test_config_validation_and_unknown_exclusion(tmp_path):
    for kwargs in (dict(smooth_s=float('nan')),dict(min_coverage=1.5),dict(smooth_s=0)):
        with pytest.raises(ValueError):Config(**kwargs)
    run=load_run(synthetic_run(tmp_path/'input',1))
    with pytest.raises(ValueError):build_evidence(run,exclusions={100:'wrong video'})
    with pytest.raises(ValueError):build_evidence(run,exclusions={1:''})


def test_encoded_media_source_identity_and_frame_counts_in_unicode_path(tmp_path):
    import cv2
    from hyrox.pose import file_hash
    root=synthetic_run(tmp_path/'input',1)
    video=tmp_path/'fixture.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(64,96))
    assert writer.isOpened()
    for i in range(90):writer.write(np.full((96,64,3),i,dtype=np.uint8))
    writer.release()
    manifest=json.loads((root/'manifest.json').read_text())
    manifest['raw_pose_metadata']['source_sha256']=file_hash(video)
    (root/'manifest.json').write_text(json.dumps(manifest))
    output=run_feedback(root,tmp_path/'中文输出',view_reviewed=True,video=video)
    media=json.loads((output/'media.json').read_text())
    assert len(media)==1 and media[0]['end_frame']-media[0]['start_frame']==90
    assert (output/media[0]['contact_sheet']).read_bytes()[:2]==b'\xff\xd8'
    req=json.loads((output/'requests/video_plus_evidence.json').read_text())
    assert req['status']=='prepared_not_executed'
    (root/'manifest.json').write_text(json.dumps({**manifest,'raw_pose_metadata':{**manifest['raw_pose_metadata'],'source_sha256':'1'*64}}))
    with pytest.raises(ValueError,match='hash'):run_feedback(root,tmp_path/'bad',view_reviewed=True,video=video)


def test_video_only_numeric_difference_is_not_called_ground_truth_error(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev,[dict(rep_id=1,clip='fixture.mp4')])['video_only']
    resp=response_fixture(req);resp['claims'][0].update(metric='wrist_minus_knee_peak_s',value=.9)
    report=audit_response(resp,req,ev)
    assert report['findings'][0]['numeric_check']=='differs_from_pipeline'
    assert report['findings'][0]['errors']==[]
    assert report['expert_correctness'] is None


def test_duration_is_defined_by_supplied_bounds_even_without_pose_evidence(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev,[dict(rep_id=1,clip='fixture.mp4')])['video_only']
    resp=response_fixture(req);resp['claims'][0]['value']=.5
    result=audit_response(resp,req,ev)
    assert result['mechanical_checks_passed']==0
    assert 'does_not_match_supplied_measurement' in result['findings'][0]['errors']


def test_plain_abstention_does_not_require_a_fabricated_coaching_citation(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    req=build_requests(ev)['evidence_only'];resp=response_fixture(req)
    resp['claims'][0].update(status='abstain',metric=None,value=None,source_ids=[],
                             observation='Insufficient evidence.',suggestion='')
    result=audit_response(resp,req,ev)
    assert result['mechanical_checks_passed']==1 and result['expert_correctness'] is None
