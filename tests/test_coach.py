"""Coaching contracts and factual regressions, not expert advice accuracy."""
import copy
import json
from pathlib import Path
import pytest

from test_feedback import synthetic_run
from hyrox.feedback.io import load_run
from hyrox.aqa.wall_ball import assess
from hyrox.aqa.coach import plans, describe, screen, depth_feedback
from hyrox.aqa.coach_model import run_model
from hyrox.aqa.coach_video import display_rows
from hyrox.aqa.coach_report import write_report
from run_wall_ball_coach import resolve_checkpoint, run_coach
from hyrox.pose import file_hash


def assessment(tmp_path):
    return assess(load_run(synthetic_run(tmp_path/'input',8)),view_reviewed=True)


def test_control_selection_is_deterministic_and_never_a_quality_pass(tmp_path):
    a=assessment(tmp_path);p=plans(a)
    assert p==plans(a) and len(p)==3
    assert all(x['category']=='control_comparison' and x['rep_id']!=x['reference_rep_id'] for x in p)
    assert all('extra_reset_after_catch' not in x['allowed_patterns'] for x in p)


def test_unreviewed_view_never_produces_model_candidates(tmp_path):
    a=assess(load_run(synthetic_run(tmp_path/'input',8)))
    assert plans(a)==[]


def test_detection_errors_cannot_be_references_or_targets(tmp_path):
    a=assess(load_run(synthetic_run(tmp_path/'input',8)),view_reviewed=True,exclusions={1:'wrong person',8:'wrong person'})
    assert all(p['rep_id'] not in (1,8) and p['reference_rep_id'] not in (1,8) for p in plans(a,8))


def test_phase_accounting_wording_does_not_turn_waiting_into_slower_squat():
    fs=[dict(metric='pre_flexion_s',target=.53,reference=.23,difference=.30),
        dict(metric='flexion_to_bottom_s',target=.57,reference=.53,difference=.04)]
    s=describe('pre_flexion_s',fs,17,1)
    assert '+0.30 s' in s and '+0.04 s' in s and 'does not establish a slower squat' in s


def valid_reply(plan):
    return dict(rep_id=plan['rep_id'],pattern='no_clear_difference',target_frames=[10,12],reference_frames=[1,2],rationale='No clear difference.')


@pytest.mark.parametrize('fault',['identity','extra_field','foreign_frame','bool_frame','too_few','pattern','duplicate'])
def test_model_contract_rejects_unsupported_output(tmp_path,fault):
    p=plans(assessment(tmp_path))[0];m=dict(target_frames=[10,12],reference_frames=[1,2]);r=valid_reply(p)
    if fault=='identity':r['rep_id']=999
    if fault=='extra_field':r['knee_angle']=98
    if fault=='foreign_frame':r['target_frames']=[10,13]
    if fault=='bool_frame':r['target_frames']=[True,12]
    if fault=='too_few':r['target_frames']=[10]
    if fault=='pattern':r['pattern']='fatigue'
    if fault=='duplicate':r['target_frames']=[10,10]
    assert not screen(p,r,m)['accepted']


def test_numeric_hallucination_is_withheld_not_only_hidden(tmp_path):
    p=plans(assessment(tmp_path))[0];m=dict(target_frames=[10,12],reference_frames=[1,2]);r=valid_reply(p)
    r['rationale']='Your knee is 250 degrees and your back is injured.'
    output=screen(p,r,m)
    assert not output['accepted']


def test_frame_index_cannot_be_reported_as_seconds(tmp_path):
    p=plans(assessment(tmp_path))[0];m=dict(target_frames=[10,12],reference_frames=[1,2]);r=valid_reply(p)
    r['rationale']='Target rep ends at 824s while the reference ends at 68s.'
    assert not screen(p,r,m)['accepted']


def test_identical_timing_claim_checked_against_numbers(tmp_path):
    p=plans(assessment(tmp_path))[0];m=dict(target_frames=[10,12],reference_frames=[1,2]);r=valid_reply(p)
    p['facts'][0]['difference']=.5;r['rationale']='Identical squat-to-throw motion timing.'
    assert not screen(p,r,m)['accepted']


def test_fixed_library_suggestion_requires_supported_pattern_and_both_sequences(tmp_path):
    p=plans(assessment(tmp_path))[0];p['allowed_patterns'].append('extra_reset_after_catch')
    m=dict(target_frames=[10,12],reference_frames=[1,2]);r=valid_reply(p);r['pattern']='extra_reset_after_catch'
    output=screen(p,r,m)
    assert output['accepted'] and 'when the catch allows it' in output['action']
    assert output['status']=='provisional_visual_interpretation'


def test_display_exclusion_preserves_validity_table():
    rows=[dict(rep_id='1',start_frame='1',bottom_frame='3',end_frame='7',depth_color='red',depth_source='mlp')]
    old=copy.deepcopy(rows);display=display_rows(rows,{1})
    assert rows==old and display[0]['depth_color']=='Unverified'
    with pytest.raises(ValueError):display_rows(rows,{2})


def test_depth_advice_respects_yellow_manual_provenance_and_detection_error(tmp_path):
    a=assessment(tmp_path);r=a['records'][0]
    v={k:r[k] for k in ('rep_id','start_frame','end_frame','bottom_frame')}
    v.update(video_id=a['video_id'],run_id=a['run_id'],depth_evidence_frame=r['bottom_frame'],depth_source='human_review',depth_color='yellow')
    assert not depth_feedback([v],a)
    v['depth_color']='red';cards=depth_feedback([v],a)
    assert cards[0]['status']=='reviewed_depth_issue'
    assert not depth_feedback([v],a,{r['rep_id']})
    v['depth_source']='mlp';assert depth_feedback([v],a)[0]['status']=='classifier_candidate_needs_replay'
    v['bottom_frame']+=1
    with pytest.raises(ValueError,match='boundary'):depth_feedback([v],a)


def test_no_missing_model_is_silently_substituted(tmp_path):
    class Missing:
        def identity(self,model):raise ValueError('Not installed')
    with pytest.raises(ValueError,match='Not installed'):run_model([],[],tmp_path/'model',client=Missing())


def test_visual_task_withholds_numbers_and_maps_cells_back_to_real_frames(tmp_path):
    p=plans(assessment(tmp_path))[0]
    media=dict(rep_id=p['rep_id'],target_frames=[10,12],reference_frames=[1,2],
               target_cells={'T01':10,'T02':12},reference_cells={'R01':1,'R02':2})
    for role in ('target','reference'):
        image=tmp_path/(role+'.jpg');image.write_bytes(b'mocked transport')
        media[role+'_model_image']=str(image);media[role+'_model_sha256']=file_hash(image)
    class Client:
        def identity(self,model):return dict(digest='fixed',capabilities=['vision'])
        def call(self,route,payload):
            task=json.loads(payload['messages'][1]['content'])
            assert task['no_numeric_measurements_provided'] is True
            assert not any(k in task for k in ('facts','observation','fps','target_start_frame'))
            return {'message':{'content':json.dumps(dict(rep_id=p['rep_id'],pattern='no_clear_difference',
                target_frames=['T01','T02'],reference_frames=['R01','R02'],rationale='The visible sequence shows no clear issue.'))}}
    outcomes=run_model([p],[media],tmp_path/'model',client=Client())
    assert outcomes[0]['screen']['target_frames']==[10,12]
    assert outcomes[0]['screen']['reference_frames']==[1,2]


def test_checkpoint_hash_and_path_are_verified(tmp_path):
    root=tmp_path/'project';d=root/'results/latest_wall_ball';d.mkdir(parents=True)
    model=d/'weights.pt';model.write_bytes(b'not trusted by its name')
    (d/'current_depth_model.json').write_text(json.dumps(dict(checkpoint='results/latest_wall_ball/weights.pt',checkpoint_sha256='wrong')))
    with pytest.raises(ValueError,match='identity'):resolve_checkpoint(root)


def test_run_bound_reviews_require_existing_analysis_before_any_run(tmp_path):
    video=tmp_path/'source.mp4';video.write_bytes(b'input')
    config=tmp_path/'review.json';config.write_text('{}')
    with pytest.raises(ValueError,match='run-bound'):
        run_coach(video,tmp_path/'outputs',depth_checkpoint=video,review_config=config)
    assert not (tmp_path/'outputs').exists()


def test_report_escapes_labels_and_does_not_show_raw_model_rationale(tmp_path):
    a=assessment(tmp_path);p=plans(a)
    out=tmp_path/'report';out.mkdir()
    result=[dict(rep_id=p[0]['rep_id'],status='withheld',error='<script>bad</script>')]
    write_report(out,a,[],p,[],result,tmp_path/'source.mp4')
    text=(out/'report.html').read_text(encoding='utf8')
    assert '<script>bad' not in text and 'No model-generated coaching displayed' in text
    with pytest.raises(FileExistsError):write_report(out,a,[],p,[],result,tmp_path/'source.mp4')
