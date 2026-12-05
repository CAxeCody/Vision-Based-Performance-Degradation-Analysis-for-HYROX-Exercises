"""Saved evaluation must preserve denominators and refuse mismatched experiment files."""
import copy
import hashlib
import json
import pytest
from evaluate_wall_ball_event_review import evaluate_saved
from hyrox.aqa.event_review import blank_annotation,case_fingerprint,screen_events
from test_event_review import fixture_case,reply


def saved(tmp_path):
    c=fixture_case();c['media']['density']='sparse'
    dense=copy.deepcopy(c);dense['media']['density']='dense'
    path=tmp_path/'cases.json';path.write_text(json.dumps([c,dense]),encoding='utf8')
    results={}
    for method,case in [('events_sparse',c),('events_dense',dense)]:
        r=reply(case)
        if method=='events_sparse':r['target']['events']['descent']=dict(status='uncertain',before_cell=None,after_cell=None)
        results[method]=[dict(case_id=case['case_id'],case_fingerprint=case_fingerprint(case),
            checked=screen_events(case['plan'],r,case['media']))]
    (tmp_path/'comparison.json').write_text(json.dumps(dict(prepared_dir=str(tmp_path),
        cases_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results=results)),encoding='utf8')
    a=blank_annotation(c['case_id'],'source',c['media'])
    a.update(reviewer='synthetic_test_reviewer',provenance='human_visual_annotation',predictions_seen=False)
    a['events']['receive']=dict(status='observed',frame_interval=[27,28])
    a['events']['descent']=dict(status='observed',frame_interval=[38,40])
    return [a]


def test_saved_evaluation_reports_coverage_and_matched_subset_without_inference(tmp_path):
    a=saved(tmp_path);result=evaluate_saved([tmp_path],a)
    assert result['methods']['events_sparse']['coverage']==.5
    assert result['methods']['events_dense']['coverage']==1
    assert result['matched_prediction_subset']['n_event_slots']==1
    assert result['model_inference_run'] is False and result['quality_accuracy'] is None


@pytest.mark.parametrize('fault',['cases_changed','duplicate_comparison','unknown_label','duplicate_label','nonindependent'])
def test_saved_evaluation_rejects_invalid_or_nonindependent_records(tmp_path,fault):
    a=saved(tmp_path);dirs=[tmp_path]
    if fault=='cases_changed':(tmp_path/'cases.json').write_text('[]',encoding='utf8')
    if fault=='duplicate_comparison':dirs.append(tmp_path)
    if fault=='unknown_label':a[0]['case_id']='another-recording:R2'
    if fault=='duplicate_label':a.append(copy.deepcopy(a[0]))
    if fault=='nonindependent':
        a[0]['predictions_seen']=True
        result=evaluate_saved(dirs,a)
        assert result['status']=='awaiting_independent_human_event_labels'
        assert result['methods']['events_dense']['n_human_events']==0
        assert result['methods']['events_dense']['midpoint_mae_s'] is None
    else:
        with pytest.raises(ValueError):evaluate_saved(dirs,a)
