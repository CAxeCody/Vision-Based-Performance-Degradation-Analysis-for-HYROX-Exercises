"""Observable-event integrity and evaluation provenance, not coaching accuracy."""
import copy
import json
from pathlib import Path
import pytest

from hyrox.aqa.event_review import (EVENTS,context_windows,empty_response,screen_events,observable_summary,
    interval_difference,blank_annotation,evaluate_events,case_fingerprint)
from hyrox.aqa.event_media import sample_frames
from hyrox.aqa.event_model import run_event_model,states_to_response,_transition,posture_proxy_details
from hyrox.aqa.event_report import write_annotation_page
from hyrox.pose import file_hash


def fixture_case():
    plan=dict(rep_id=2,reference_rep_id=1,fps=30.,target_start_frame=30,target_end_frame=90,
        reference_start_frame=100,reference_end_frame=160,source_sha256='a'*64)
    windows=context_windows(plan,180)
    media=dict(rep_id=2,reference_rep_id=1,source_sha256='a'*64,windows=windows,density='dense',
        target_cells={'T01':15,'T02':25,'T03':35,'T04':45,'T05':55,'T06':65,'T07':75,'T08':85},
        reference_cells={'R01':85,'R02':95,'R03':105,'R04':115,'R05':125,'R06':135,'R07':145,'R08':155},
        frame_timestamps_s={str(f):f/30 for f in range(180)})
    return dict(case_id='source:R2',source_group_id='source',plan=plan,media=media)


def reply(case):
    r=empty_response(2)
    for role,prefix in [('target','T'),('reference','R')]:
        r[role]['view_status']='usable'
        pairs={'receive':(2,3),'descent':(3,4),'bottom':(4,5),'rise_settled':(5,6),'arm_rise':(5,6),'release':(6,7)}
        for event,(a,b) in pairs.items():
            r[role]['events'][event]=dict(status='observed',before_cell=f'{prefix}{a:02d}',after_cell=f'{prefix}{b:02d}')
    return r


def test_extra_visual_context_does_not_move_original_boundaries():
    c=fixture_case();original=copy.deepcopy(c['plan']);w=context_windows(c['plan'],180)
    assert c['plan']==original
    assert w['target']['start_frame']<30 and w['target']['rep_start_frame']==30
    p=dict(c['plan'],target_start_frame=0,target_end_frame=20)
    assert context_windows(p,180)['target']['pre_context_truncated']


def test_dense_sampling_has_identical_window_and_includes_sparse_samples():
    w=dict(start_frame=10,end_frame=100)
    sparse=sample_frames(w,[31,50,78],density='sparse')
    dense=sample_frames(w,[31,50,78],density='dense')
    assert set(sparse)<=set(dense) and min(dense)==10 and max(dense)==99
    assert len(dense)>len(sparse)


def test_receiving_after_descent_and_arm_during_rise_are_not_rejected():
    c=fixture_case();r=reply(c)
    r['target']['events']['receive']=dict(status='observed',before_cell='T04',after_cell='T05')
    checked=screen_events(c['plan'],r,c['media'])
    assert checked['accepted']
    assert checked['roles']['target']['receive_to_descent_interval_s'][1]<=0
    assert observable_summary(checked,c['media'])['action'] is None


@pytest.mark.parametrize('fault',['identity','foreign','reverse','one_frame','extra_field','order','uncertain_filled','occluded_observed','held_duplicates'])
def test_invalid_event_claims_are_withheld(fault):
    c=fixture_case();r=reply(c)
    if fault=='identity':r['rep_id']=True
    if fault=='foreign':r['target']['events']['receive']['before_cell']='R01'
    if fault=='reverse':r['target']['events']['receive'].update(before_cell='T04',after_cell='T03')
    if fault=='one_frame':r['target']['events']['receive'].update(before_cell='T03',after_cell='T03')
    if fault=='extra_field':r['quality_score']=100
    if fault=='order':r['target']['events']['bottom'].update(before_cell='T07',after_cell='T08')
    if fault=='uncertain_filled':r['target']['events']['receive']['status']='uncertain'
    if fault=='occluded_observed':r['target']['view_status']='occluded'
    if fault=='held_duplicates':r['target']['upright_ball_held_cells']=['T03','T03']
    assert not screen_events(c['plan'],r,c['media'])['accepted']


def test_missing_events_stay_null_and_never_create_zero_delay_or_advice():
    c=fixture_case();checked=screen_events(c['plan'],empty_response(2),c['media'])
    assert checked['accepted']
    summary=observable_summary(checked,c['media'])
    assert summary['action'] is None and all(o['interval_s'] is None for o in summary['observations'])


def test_separated_events_alone_do_not_prove_an_upright_hold():
    c=fixture_case();r=reply(c)
    r['target']['events']['receive'].update(before_cell='T01',after_cell='T02')
    r['target']['events']['descent'].update(before_cell='T04',after_cell='T05')
    summary=observable_summary(screen_events(c['plan'],r,c['media']),c['media'])
    assert summary['observations'][0]['status']=='no_resolved_upright_hold'
    r['target']['upright_ball_held_cells']=['T02','T03','T04']
    summary=observable_summary(screen_events(c['plan'],r,c['media']),c['media'])
    assert summary['observations'][0]['status']=='visible_separation_candidate'
    assert summary['action'] is None and not summary['observations'][0]['technical_fault']


def test_time_uncertainty_is_propagated_not_replaced_by_point_estimate():
    assert interval_difference([1.0,1.2],[.9,1.1])==pytest.approx([-.1,.3])
    c=fixture_case();c['media']['frame_timestamps_s']['25']=0
    with pytest.raises(ValueError,match='timestamp'):screen_events(c['plan'],reply(c),c['media'])


@pytest.mark.parametrize('provenance,seen,reviewer',[('assistant_visual_preannotation',False,'assistant'),
    ('local_vision_model',False,'model'),('human_visual_annotation',True,'reviewer'),
    ('human_visual_annotation',None,'reviewer'),('human_visual_annotation',False,None)])
def test_nonindependent_annotations_never_become_official_ground_truth(provenance,seen,reviewer):
    c=fixture_case();a=blank_annotation(c['case_id'],'source',c['media'])
    a.update(provenance=provenance,predictions_seen=seen,reviewer=reviewer)
    a['events']['receive']=dict(status='observed',frame_interval=[27,28])
    result=evaluate_events([c],[],[a])
    assert result['n_human_events']==0 and result['coverage'] is None
    assert result['status']=='awaiting_independent_human_event_labels'


def test_event_error_reports_abstention_and_uncertainty_without_quality_accuracy():
    c=fixture_case();a=blank_annotation(c['case_id'],'source',c['media'])
    a.update(provenance='human_visual_annotation',predictions_seen=False,reviewer='human')
    a['events']['receive']=dict(status='observed',frame_interval=[27,28])
    a['events']['descent']=dict(status='observed',frame_interval=[38,40])
    r=reply(c);r['target']['events']['descent']=dict(status='uncertain',before_cell=None,after_cell=None)
    pred=dict(case_id=c['case_id'],case_fingerprint=case_fingerprint(c),checked=screen_events(c['plan'],r,c['media']))
    result=evaluate_events([c],[pred],[a])
    assert result['n_human_events']==2 and result['coverage']==.5
    assert result['interval_distance_mae_s']==0 and result['mean_prediction_width_s']>0
    assert result['quality_accuracy'] is None
    pred['case_fingerprint']='forged'
    with pytest.raises(ValueError,match='frozen'):evaluate_events([c],[pred],[a])


def test_model_transport_excludes_pose_numbers_and_ground_truth(tmp_path):
    c=fixture_case()
    c['media']['review_frames']={}
    for f in range(180):
        p=tmp_path/(str(f)+'.jpg');p.write_bytes(f'mock transport {f}'.encode())
        c['media']['review_frames'][str(f)]=dict(path=str(p),sha256=file_hash(p))
    class Client:
        calls=0
        def identity(self,model):return dict(digest='fixed',capabilities=['vision'])
        def call(self,route,payload):
            self.calls+=1
            assert len(payload['messages'][1]['images'])==1
            task=payload['messages'][1]['content']
            assert 'fps' not in task and 'facts' not in task and 'annotations' not in task
            return dict(message=dict(content=json.dumps(dict(ball_relation='unclear',body_position='bent',arm_position='unclear'))),done_reason='stop')
    client=Client()
    result=run_event_model([c],tmp_path/'model',client=client,state_bank=tmp_path/'bank')
    assert result[0]['checked']['accepted'] and result[0]['summary']['action'] is None
    calls=client.calls
    again=run_event_model([c],tmp_path/'again',client=client,state_bank=tmp_path/'bank')
    assert client.calls==calls and again[0]['checked']==result[0]['checked']


def test_temporal_state_transitions_need_support_and_keep_unknown_gap_width():
    assert _transition(['separated','apparent_contact','apparent_contact'],'separated','apparent_contact')==[]
    assert _transition(['separated','separated','unclear','apparent_contact','apparent_contact'],'separated','apparent_contact')==[(1,3)]
    c=fixture_case();r=states_to_response(c,{})
    assert all(e['status']=='uncertain' for e in r['target']['events'].values())
    assert all(e['before_cell'] is None for e in r['target']['events'].values())


def test_state_proxy_report_does_not_mislabel_above_head_as_arm_motion_onset():
    c=fixture_case();checked=screen_events(c['plan'],reply(c),c['media'])
    details=posture_proxy_details(c,{},checked)
    assert 'not start of arm movement' in details['roles']['target']['events']['arm_rise']['estimand']
    summary=observable_summary(details,c['media'])
    assert 'hands above the head' in summary['observations'][1]['observation']
    assert 'not verified catch, descent onset or arm-motion onset' in summary['observations'][1]['observation']
    assert summary['action'] is None


def test_left_censored_receive_can_report_sampled_overlap_without_inventing_catch():
    c=fixture_case();r=reply(c)
    r['target']['events']['receive']=dict(status='uncertain',before_cell=None,after_cell=None)
    r['target']['upright_ball_held_cells']=['T01','T02','T03']
    checked=posture_proxy_details(c,{},screen_events(c['plan'],r,c['media']))
    span=checked['roles']['target']['apparent_upright_overlap_run']
    assert span['sample_span_s']==pytest.approx(20/30)
    assert not span['continuous_hold_verified']
    summary=observable_summary(checked,c['media'])
    assert summary['observations'][0]['status']=='unverified'
    assert summary['observations'][-1]['status']=='replay_candidate'
    assert summary['action'] is None


def test_disjoint_overlap_citations_do_not_prove_a_consecutive_hold():
    c=fixture_case();r=reply(c)
    r['target']['upright_ball_held_cells']=['T01','T04','T07']
    checked=posture_proxy_details(c,{},screen_events(c['plan'],r,c['media']))
    assert checked['roles']['target']['apparent_upright_overlap_run'] is None


def test_expanded_context_anchors_target_bend_instead_of_neighbouring_longer_bend():
    c=fixture_case();c['plan']['target_bottom_frame']=65
    states={str(f):dict(body_position=b,ball_relation='apparent_contact',arm_position='front')
        for f,b in zip(c['media']['target_cells'].values(),['bent','bent','bent','upright','upright','bent','bent','upright'])}
    result=states_to_response(c,states)
    assert result['target']['events']['descent']==dict(status='observed',before_cell='T05',after_cell='T06')


def test_annotation_page_is_prediction_blind_and_escapes_embedded_payload(tmp_path):
    c=fixture_case();c['case_id']='</script><script>bad()</script>'
    c['split']='development';c['media']['raw_video_used_for_review']=str(tmp_path/'video.mp4')
    c['media']['review_frames']={str(f):dict(path=str(tmp_path/f'{f}.jpg'),sha256='x') for f in range(180)}
    labels=[blank_annotation(c['case_id'],'source',c['media'],role) for role in ('target','reference')]
    write_annotation_page(tmp_path,[c],labels)
    text=(tmp_path/'annotate.html').read_text(encoding='utf8')
    assert '</script><script>bad()' not in text
    assert 'raw_response' not in text and 'case_fingerprint' not in text
    with pytest.raises(FileExistsError):write_annotation_page(tmp_path,[c],labels)
