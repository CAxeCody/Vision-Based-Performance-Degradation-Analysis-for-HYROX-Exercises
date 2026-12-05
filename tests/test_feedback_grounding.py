"""Grounding regressions use synthetic signals, not expert coaching labels."""
import copy
import json
from pathlib import Path

import pytest

from test_feedback import synthetic_run
from hyrox.feedback.io import load_run
from hyrox.feedback.wall_ball import build_evidence
from hyrox.feedback.protocol import build_requests, audit_response, digest
from hyrox.feedback.grounding import PROTOCOL, PREVIOUS_PROTOCOL, METRICS, screened_feedback, focused_phase_request
from hyrox.feedback.local_model import run_local, response_schema
from hyrox.feedback.report import comparison_report
from run_wall_ball_feedback import run_feedback, revise_feedback_run


def fixture(tmp_path, condition='evidence_only', compact=False):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',1)),view_reviewed=True)
    media=[] if condition=='evidence_only' else [dict(rep_id=1,start_frame=0,end_frame=90,
        sampled_frames=[0,11,22,33,44,55,66,77,89],contact_sheet='fixture.jpg')]
    req=build_requests(ev,media)[condition]
    if not compact:
        req['protocol']=PREVIOUS_PROTOCOL
        req['request_sha256']=digest({k:v for k,v in req.items() if k!='request_sha256'})
    return ev,req


def response_for(req,metric='wrist_minus_knee_peak_s'):
    fact=next(f for f in req['measurement_facts'] if f['metric']==metric)
    claim=dict(rep_id=1,status='observation',evidence_frame=fact['evidence_frame'],
        metric=fact['metric'],quantity=fact['quantity'],unit=fact['unit'],value=fact['value'],
        evidence_ids=[fact['fact_id']],observation=fact['statement'],
        visual_observation='',visual_frames=[],suggestion_kind='none',suggestion='',
        uncertainty='No validated ideal timing or coaching diagnosis is available.',source_ids=[])
    if req['protocol']==PROTOCOL:
        for key in ('evidence_frame','metric','quantity','unit','value','observation'):
            claim.pop(key)
        claim['primary_fact_id']=fact['fact_id']
    return dict(request_sha256=req['request_sha256'],model='fixture-only',provider='ollama_local',claims=[claim])


def test_definitions_separate_speed_peak_lag_height_duration_and_timestamp(tmp_path):
    ev,req=fixture(tmp_path)
    assert req['protocol']==PREVIOUS_PROTOCOL
    assert digest({k:v for k,v in req.items() if k!='request_sha256'})==req['request_sha256']
    lag=next(f for f in req['measurement_facts'] if f['metric']=='wrist_minus_knee_peak_s')
    assert lag['unit']=='s' and lag['quantity']=='speed_peak_time_difference'
    assert lag['value']==pytest.approx(.2)
    assert 'angular-velocity' in lag['statement']
    assert 'not wrist height' in lag['statement']
    assert req['repetitions'][0]['duration_s']==3
    response=response_for(req)
    assert audit_response(response,req,ev)['mechanical_checks_passed']==1


@pytest.mark.parametrize('bad,expected',[
    ('height','metric_explanation_not_canonical'),
    ('quantity','metric_quantity_or_unit_mismatch'),
    ('unit','metric_quantity_or_unit_mismatch'),
    ('timestamp','does_not_match_supplied_measurement'),
    ('unknown_ref','unknown_or_unavailable_evidence'),
    ('missing_ref','missing_primary_evidence'),
    ('wrong_frame','incorrect_metric_frame'),
    ('end_frame','frame_outside_half_open_rep'),
    ('bad_source','invalid_source_reference'),
    ('uncited_image','visual_frame_not_supplied'),
    ('faster','unsupported_prescriptive_correction'),
    ('fatigue','unsupported_quality_or_contact_claim'),
    ('vague','review_cue_missing_specific_rep'),
    ('abstain','abstention_contains_claim'),
])
def test_bad_claims_are_withheld_without_rewriting_original(tmp_path,bad,expected):
    ev,req=fixture(tmp_path)
    response=response_for(req);c=response['claims'][0]
    if bad=='height':c['observation']='Wrist height relative to knee peak is 0.2s.'
    if bad=='quantity':c['quantity']='elapsed_time'
    if bad=='unit':c['unit']='degrees'
    if bad=='timestamp':c['value']=1.2
    if bad=='unknown_ref':c['evidence_ids']=['invented']
    if bad=='missing_ref':c['evidence_ids']=[]
    if bad=='wrong_frame':c['evidence_frame']=0
    if bad=='end_frame':c['evidence_frame']=90
    if bad=='bad_source':c['source_ids']=['made-up-coach']
    if bad=='uncited_image':c.update(visual_observation='Hands raised.',visual_frames=[30])
    if bad in ('faster','fatigue','vague'):
        c.update(suggestion_kind='review_cue',source_ids=['CF_WALL_BALL'],suggestion={
            'faster':'For Rep 1, you should move faster to fix the lag.',
            'fatigue':'Rep 1 shows fatigue.',
            'vague':'Check coordination.'}[bad])
    if bad=='abstain':c['status']='abstain'
    original=copy.deepcopy(response)
    audit=audit_response(response,req,ev)
    assert expected in audit['findings'][0]['errors']
    assert audit['mechanical_checks_passed']==0
    screened=screened_feedback(response,audit,req)
    assert screened['accepted_for_review']==[] and screened['withheld']
    assert response==original and screened['expert_approved'] is False


def test_image_only_has_duration_not_pose_peaks_and_frames_must_be_supplied(tmp_path):
    ev,req=fixture(tmp_path,'video_only')
    assert {f['metric'] for f in req['measurement_facts']}=={'duration_s'}
    assert req['evidence'] is None and req['whole_sequence_context'] is None
    response=response_for(req,'duration_s');c=response['claims'][0]
    c.update(visual_observation='Synthetic visual test fixture.',visual_frames=[22])
    result=audit_response(response,req,ev)
    assert result['mechanical_checks_passed']==1
    assert result['findings'][0]['visual_review']=='pending'
    c['visual_frames']=[30]  # In the rep but absent from the contact sheet.
    assert 'visual_frame_not_supplied' in audit_response(response,req,ev)['findings'][0]['errors']
    c['metric']='wrist_minus_knee_peak_s'
    assert 'unavailable_measurement' in audit_response(response,req,ev)['findings'][0]['errors']


def test_abstention_has_no_manufactured_coaching_claim_or_citation(tmp_path):
    ev,req=fixture(tmp_path)
    response=response_for(req);c=response['claims'][0]
    c.update(status='abstain',metric=None,quantity=None,unit=None,value=None,evidence_ids=[],
        observation='Insufficient evidence for a movement correction.',evidence_frame=0)
    audit=audit_response(response,req,ev)
    assert audit['mechanical_checks_passed']==1 and audit['expert_correctness'] is None
    assert screened_feedback(response,audit,req)['technique_corrections']==[]


def test_no_interpretation_from_missing_or_blocked_measurements(tmp_path):
    ev,req=fixture(tmp_path)
    ev['repetitions'][0]['timing_eligible']=False
    req=build_requests(ev)['evidence_only']
    assert {f['metric'] for f in req['measurement_facts']}=={'duration_s'}
    ev['repetitions'][0]['duration_s']=.5
    with pytest.raises(ValueError,match='boundaries'):build_requests(ev)


def test_none_and_duplicates_are_not_successful_advice(tmp_path):
    ev,req=fixture(tmp_path);response=response_for(req)
    response['claims'].append(copy.deepcopy(response['claims'][0]))
    result=audit_response(response,req,ev)
    assert 'duplicate_rep' in result['findings'][1]['errors']
    response['claims']=[]
    assert audit_response(response,req,ev)['missing_rep_ids']==[1]


def test_revision_preserves_frozen_inputs_and_rejects_tampering(tmp_path):
    old=run_feedback(synthetic_run(tmp_path/'input',1),tmp_path/'old',view_reviewed=True,protocol='legacy_v1')
    before={str(p.relative_to(old)):p.read_bytes() for p in old.rglob('*') if p.is_file()}
    new=revise_feedback_run(old,tmp_path/'new')
    assert (new/'evidence.json').read_bytes()==(old/'evidence.json').read_bytes()
    assert {str(p.relative_to(old)):p.read_bytes() for p in old.rglob('*') if p.is_file()}==before
    req=json.loads((new/'requests/evidence_only.json').read_text())
    assert req['protocol']==PROTOCOL
    receipt=json.loads((new/'revision.json').read_text())
    assert receipt['measurements_changed'] is False and receipt['independent_test'] is False
    with pytest.raises(ValueError,match='outside'):revise_feedback_run(old,old/'nested')
    (old/'evidence.json').write_text('{}')
    with pytest.raises(ValueError,match='hash'):revise_feedback_run(old,tmp_path/'bad')


def test_actual_transport_and_report_keep_bad_raw_text_but_withhold_advice(tmp_path):
    root=run_feedback(synthetic_run(tmp_path/'input',1),tmp_path/'out',view_reviewed=True)
    class Fake:
        calls=0
        def identity(self,model):return dict(model=model,digest='synthetic',capabilities=['vision'],runtime={'version':'fixture'})
        def call(self,route,payload):
            self.calls+=1
            req=json.loads(payload['messages'][1]['content'])['task']
            assert 'primary_fact_id' in response_schema(req,'fixture-only')['properties']['claims']['items']['properties']
            response=response_for(req)
            response['claims'][0]['observation']='Wrist height is 0.2 seconds.'
            return dict(message={'content':json.dumps(response)},done_reason='stop')
    client=Fake()
    output=run_local(root,'evidence_only',model='fixture-only',client=client)
    assert client.calls==1
    raw=json.loads((output/'response.json').read_text())
    assert raw['claims'][0]['observation']=='Wrist height is 0.2 seconds.'
    screened=json.loads((output/'screened_feedback.json').read_text())
    assert not screened['accepted_for_review'] and screened['withheld']
    report=comparison_report(root,[output])
    assert 'Withheld:' in report.read_text(encoding='utf8')


def test_compact_fact_selection_resolves_numbers_and_frames_without_model_copying(tmp_path):
    ev,req=fixture(tmp_path,compact=True)
    response=response_for(req)
    assert 'value' not in response['claims'][0] and 'observation' not in response['claims'][0]
    report=audit_response(response,req,ev)
    assert report['mechanical_checks_passed']==1
    assert report['findings'][0]['numeric_check']=='selected_supplied_fact_not_model_measurement'
    screened=screened_feedback(response,report,req)
    fact=screened['accepted_for_review'][0]['primary_fact']
    assert fact['value']==pytest.approx(.2)
    assert fact['evidence_frame']==ev['repetitions'][0]['events']['wrist']['frame']


@pytest.mark.parametrize('problem,expected',[
    ('unknown_fact','unknown_or_wrong_rep_primary_fact'),
    ('unavailable','unknown_or_wrong_rep_primary_fact'),
    ('decimal_in_prose','numeric_prose_outside_typed_facts'),
    ('uncited_rep','uncited_rep_in_suggestion'),
])
def test_compact_claims_cannot_invent_facts_measurements_or_comparisons(tmp_path,problem,expected):
    ev,req=fixture(tmp_path,compact=True)
    response=response_for(req);c=response['claims'][0]
    c.update(suggestion_kind='review_cue',source_ids=['CF_WALL_BALL'],suggestion='Replay Rep 1 to review the extension transition.')
    if problem=='unknown_fact':c['primary_fact_id']='invented'
    if problem=='unavailable':c['primary_fact_id']=None
    if problem=='decimal_in_prose':c['suggestion']='Rep 1 has a wrist height of 0.2 seconds.'
    if problem=='uncited_rep':c['suggestion']='Compare Rep 1 and Rep 99.'
    report=audit_response(response,req,ev)
    assert expected in report['findings'][0]['errors']
    assert not screened_feedback(response,report,req)['accepted_for_review']


def test_comparison_facts_use_fixed_reference_and_do_not_imply_ideal_form(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',3)),view_reviewed=True)
    request=build_requests(ev)['evidence_only']
    facts={f['fact_id']:f for f in request['measurement_facts']}
    comparison=facts['rep_3.versus_rep_1.ascent_s']
    assert comparison['value']==pytest.approx(0)
    assert comparison['reference_rep_id']==1
    assert 'not known to be ideal' in comparison['limitation']
    assert comparison['supporting_fact_ids']==['rep_3.ascent_s','rep_1.ascent_s']
    assert request['review_tasks']==[]


def test_phase_review_tasks_use_supplied_intervals_without_quality_labels(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',2)),view_reviewed=True)
    row=ev['repetitions'][1]
    row['start_frame']-=3
    row['duration_s']+=.1
    row['descent_s']+=.1
    row['ascent_fraction']=(row['extension_frame']-row['bottom_frame'])/(row['end_frame']-row['start_frame'])
    req=build_requests(ev)['evidence_only']
    assert len(req['review_tasks'])==1
    task=req['review_tasks'][0]
    assert task['rep_id']==2 and task['reference_rep_id']==1
    assert 'Do not infer why' in task['question']
    assert set(task['relevant_fact_ids']) <= {f['fact_id'] for f in req['measurement_facts']}
    assert build_requests(ev,[dict(rep_id=1)])['video_only']['review_tasks']==[]
    focused=focused_phase_request(req,digest)
    assert focused['request_variant']=='focused_phase_comparison'
    assert focused['phase_change_summary'][0]['rep_id']==2
    full={f['fact_id']:f for f in req['measurement_facts']}
    assert all(full[f['fact_id']]==f for f in focused['measurement_facts'])
    assert not any(f['metric'].startswith('wrist') for f in focused['measurement_facts'])
    assert digest({k:v for k,v in focused.items() if k!='request_sha256'})==focused['request_sha256']


def test_wrong_claim_that_supplied_comparisons_are_missing_is_withheld(tmp_path):
    ev,_=build_evidence(load_run(synthetic_run(tmp_path/'input',2)),view_reviewed=True)
    req=build_requests(ev)['evidence_only']
    response=response_for(req,'duration_s');c=response['claims'][0]
    c.update(rep_id=2,primary_fact_id='rep_2.duration_s',evidence_ids=['rep_2.duration_s'],
        uncertainty='No comparison facts available for Rep 2. No review cue is supported.')
    result=audit_response(response,req,ev)
    assert 'falsely_claimed_missing_comparison_evidence' in result['findings'][0]['errors']
    assert not screened_feedback(response,result,req)['accepted_for_review']
