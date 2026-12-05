"""Known perturbations and contract safety, not validation of coaching efficacy."""
import copy
import json
import numpy as np
import pytest

from test_feedback import synthetic_run
from hyrox.feedback.io import load_run, assert_unchanged
from hyrox.aqa.core import Metric, compare, trends
from hyrox.aqa.wall_ball import assess, progress_gap, descent_progress_event, review_cues, metric_definitions
from hyrox.aqa.evaluation import blank_reviews, evaluate, dimension_state
from run_aqa import run_aqa


def fixture(tmp_path):
    return load_run(synthetic_run(tmp_path/'input',8))


def test_identical_cycles_do_not_become_quality_passes(tmp_path):
    run=fixture(tmp_path);a=assess(run,view_reviewed=True)
    assert a['reference_rep_ids']==[1,2,3]
    assert not a['review_cues']
    assert a['quality_score'] is None and a['degradation_score'] is None
    assert a['trends']['duration_s']['change']==0
    assert a['records'][0]['metrics']['wrist_minus_knee_peak_s']['value']==pytest.approx(.2,abs=1/30)
    assert_unchanged(run)


def test_localized_hip_delay_and_offset_invariance(tmp_path):
    run=fixture(tmp_path)
    for i,row in enumerate(run['frames'][360:450]):
        t=i/30
        row['left_hip_deg']=str(45+130/(1+np.exp(-(t-1.2)/.06)))
    a=assess(run,view_reviewed=True)
    assert any(c['rep_id']==5 and c['metric']=='hip_minus_knee_peak_s' for c in a['review_cues'])
    assert all(c['rep_id']==5 for c in a['review_cues'])
    for row in run['frames']:
        row['left_knee_deg']=str(float(row['left_knee_deg'])+2)
        row['left_hip_deg']=str(float(row['left_hip_deg'])-3)
    b=assess(run,view_reviewed=True)
    for x,y in zip(a['records'],b['records']):
        for name in ('knee_hip_progress_gap','knee_range_deg','hip_range_deg','hip_minus_knee_peak_s'):
            assert x['metrics'][name]['value']==pytest.approx(y['metrics'][name]['value'],abs=1e-10)


@pytest.mark.parametrize('failure',['view','identity','interpolated_event','missing_hip','fragmented'])
def test_bad_source_or_missing_data_abstain(tmp_path,failure):
    run=fixture(tmp_path);kwargs=dict(view_reviewed=True)
    if failure=='view':kwargs['view_reviewed']=False
    if failure=='identity':kwargs['exclusions']={5:'reviewed wrong person'}
    if failure=='interpolated_event':run['rep_extras'][5]['events_interpolated']='1'
    if failure=='missing_hip':
        for r in run['extras'][360:450]:r['left_hip_visibility']='0.1'
    if failure=='fragmented':
        for r in run['frames'][382:390]:r['left_hip_deg']=''
    a=assess(run,**kwargs)
    if failure=='fragmented':
        assert a['records'][4]['metrics']['hip_range_deg']['value'] is None
        assert a['records'][4]['metrics']['knee_hip_progress_gap']['value'] is None
    else:
        assert not any(f['rep_id']==5 and f['status']=='review' for f in a['findings'])
    if failure=='view':assert a['reference_rep_ids']==[]


def test_reference_rules_and_small_samples(tmp_path):
    run=fixture(tmp_path)
    with pytest.raises(ValueError):assess(run,view_reviewed=True,reference_ids=[1,1,2])
    with pytest.raises(ValueError):assess(run,view_reviewed=True,reference_ids=[1,2,999])
    with pytest.raises(ValueError):assess(run,view_reviewed=True,reference_ids=[1,2,5],exclusions={5:'wrong person'})
    a=assess(run,view_reviewed=True,reference_ids=[1,2])
    assert all(f['status']=='unverified' for f in a['findings'])


def test_camera_take_groups_do_not_share_references(tmp_path):
    run=fixture(tmp_path)
    groups=[dict(group_id='view_a',rep_ids=[1,2,3,4]),dict(group_id='view_b',rep_ids=[5,6,7,8])]
    a=assess(run,view_reviewed=True,comparison_groups=groups)
    assert a['reference_rep_ids']==[1,2,3,5,6,7]
    assert a['trends']=={}
    assert all(set(f['reference_rep_ids']) <= ({1,2,3} if f['rep_id']<5 else {5,6,7}) for f in a['findings'])
    groups[1]['rep_ids'].append(4)
    with pytest.raises(ValueError):assess(run,view_reviewed=True,comparison_groups=groups)


def test_waiting_time_not_mislabeled_as_active_descent():
    motion=np.linspace(175,50,25)
    a=np.r_[np.full(12,175.),motion]
    b=np.r_[np.full(27,175.),motion]
    fa=descent_progress_event(a,0,len(a)-1,30,.17)
    fb=descent_progress_event(b,0,len(b)-1,30,.17)
    assert fb-fa==15
    assert len(a)-1-fa==len(b)-1-fb
    a[5]=np.nan
    assert descent_progress_event(a,0,len(a)-1,30,.17) is None


def test_duration_explanation_preserves_phase_accounting(tmp_path):
    a=assess(fixture(tmp_path),view_reviewed=True)
    row=a['records'][4]
    for key in ('duration_s','start_to_bottom_s','pre_flexion_s'):
        row['metrics'][key]['value']+=.6
    fs=compare(a['records'],metric_definitions(30),[1,2,3])
    cues=review_cues(a['records'],fs,[1,2,3],30)
    onset=next(c for c in cues if c['metric']=='start_to_bottom_s')
    assert onset['phase_differences_s']['pre_flexion_s']==pytest.approx(.6)
    assert onset['phase_differences_s']['flexion_to_bottom_s']==pytest.approx(0)
    full=next(c for c in cues if c['metric']=='duration_s')
    assert sum(full['phase_differences_s'].values())==pytest.approx(.6)


def test_progress_requires_observed_endpoints_and_does_not_fill_gap():
    k=np.linspace(50,170,40);h=k+2
    assert progress_gap(k,h,0,39,30)['value']==pytest.approx(0)
    h[-1]=np.nan
    assert progress_gap(k,h,0,39,30)['value'] is None
    assert np.isnan(h[-1])


def test_generic_engine_accepts_other_exercise_without_squat_events():
    metric=Metric('pull_interval','rhythm','s','Hand-over-hand cycle duration.',.1)
    rows=[dict(rep_id=i,eligible=True,blocked_reasons=[],metrics={'pull_interval':dict(
        value=1 if i<4 else 2,stable=i!=5,reason='measured',coverage=1.,start_frame=i*10,end_frame=i*10+10)}) for i in range(1,6)]
    guarded=compare(rows,[metric],[1,2,3]);raw=compare(rows,[metric],[1,2,3],require_stability=False)
    assert guarded[3]['status']=='review' and guarded[4]['status']=='unverified'
    assert raw[4]['status']=='review'
    assert trends(rows,[metric])['pull_interval']['change'] is None


def test_unlabeled_data_and_no_output_identity_leakage(tmp_path):
    a=assess(fixture(tmp_path),view_reviewed=True)
    reviews=blank_reviews(a)
    assert all(set(r)=={'video_id','run_id','rep_id','dimension','label','reviewer','notes'} and r['label']=='' for r in reviews)
    result=evaluate(a,reviews)
    assert result['status']=='awaiting_independent_labels'
    assert all(r['precision'] is None for r in result['metrics'])
    reviews[0]['video_id']='different'
    with pytest.raises(ValueError):evaluate(a,reviews)


def test_abstention_not_called_successful_negative(tmp_path):
    a=assess(fixture(tmp_path),view_reviewed=True)
    for fs in a['ablations'].values():
        for f in fs:
            if f['rep_id']==5:f['status']='unverified'
    row=dict(video_id=a['video_id'],run_id=a['run_id'],rep_id=5,dimension='rhythm',label='present',reviewer='unit-test-rater',notes='synthetic')
    ev=evaluate(a,[row])['metrics'][0]
    assert ev['recall_all_positives']==0 and ev['decision_coverage']==0
    assert ev['precision'] is None and ev['tn']==0
    with pytest.raises(ValueError):evaluate(a,[row,row])


def test_run_keeps_inputs_and_returns_versioned_reports(tmp_path,monkeypatch):
    import socket
    monkeypatch.setattr(socket,'create_connection',lambda *a,**k:pytest.fail('Network forbidden'))
    root=synthetic_run(tmp_path/'input',8);source=load_run(root)
    review=tmp_path/'review.json'
    review.write_text(json.dumps(dict(video_sha256='0'*64,run_id='fixture',view_reviewed=True,reviewer='synthetic reviewer')))
    p=run_aqa(root,tmp_path/'out',review_config=review)
    q=run_aqa(root,tmp_path/'out',review_config=review)
    assert p!=q and (p/'report.html').exists()
    assert json.loads((p/'evaluation.json').read_text())['status']=='awaiting_independent_labels'
    assert_unchanged(source)
    with pytest.raises(ValueError):run_aqa(root,root/'out')
    with pytest.raises(ValueError):run_aqa(root,tmp_path/'out',exercise='sandbag_lunge')
    review.write_text(json.dumps(dict(video_sha256='wrong',run_id='fixture',view_reviewed=True,reviewer='x')))
    with pytest.raises(ValueError):run_aqa(root,tmp_path/'out',review_config=review)
