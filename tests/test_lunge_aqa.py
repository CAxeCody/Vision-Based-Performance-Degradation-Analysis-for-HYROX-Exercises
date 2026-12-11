"""Synthetic behavioral tests, never evidence of real AQA accuracy."""
import copy
import csv
import json
import numpy as np
import pytest
from test_sandbag_lunge import alternating_pose
from run_lunge_assessment import run as assessment_run
from run_lunge_aqa import load_source, run
from hyrox.aqa.sandbag_lunge import assess


def source_and_review(tmp_path, repeats=8):
    pose = alternating_pose()
    pose.landmarks = np.tile(pose.landmarks,(repeats,1,1))
    pose.detected = np.tile(pose.detected,repeats)
    pose.metadata['decoded_frames'] = len(pose.landmarks)
    pose.cache_path = tmp_path/'raw.npz';pose.cache_path.write_bytes(b'synthetic')
    directory = assessment_run(pose,tmp_path/'analysis')
    source = load_source(directory)
    review = dict(video_sha256=pose.metadata['source_sha256'],run_id=source['manifest']['run_id'],
                  reviewer='synthetic_fixture',view_reviewed=True)
    return source,review


def test_references_and_trends_are_same_leg_nonoverlapping(tmp_path):
    s,review = source_and_review(tmp_path)
    before = copy.deepcopy(s['repetitions'])
    result = assess(s,review=review)
    assert result['status']=='descriptive_review_available'
    for group in result['references']:
        assert len(group['reference_rep_ids'])==3
        assert all(r['leading_leg']==group['leading_leg'] for r in result['records'] if r['rep_id'] in group['reference_rep_ids'])
    for metrics in result['group_trends'].values():
        t = metrics['ascent_s']
        assert set(t['first_ids']).isdisjoint(t['last_ids'])
        assert t['change']==pytest.approx(0.)
    assert all(f['status']!='review' for f in result['findings'])
    assert result['quality_score'] is None and result['degradation_score'] is None
    assert before==s['repetitions']


def test_no_review_short_clip_and_unknown_leg_abstain(tmp_path):
    s,review = source_and_review(tmp_path,1)
    r = assess(s)
    assert not any(x['eligible'] for x in r['records'])
    assert all(x['status']=='unverified' for x in r['findings'])
    assert assess(s,review=review)['status']=='insufficient_comparison_evidence'
    s['extras'][0]['leading_leg']='unknown'
    r = assess(s,review=review)
    assert any(f['leading_leg']=='unknown' and f['status']=='unverified' for f in r['findings'])
    assert all(m['change'] is None for g in r['group_trends'].values() for m in g.values())


def test_slow_late_ascent_is_flagged_against_earlier_same_leg(tmp_path):
    s,review = source_and_review(tmp_path)
    # Simulate a genuinely slower final frozen cycle, maintaining ordering.
    final = s['extras'][-1]
    old_end = final['end_frame'];final['extension_frame'] += 15;final['end_frame'] += 15
    s['frames'].extend(copy.deepcopy(s['frames'][old_end-15:old_end]))
    r = assess(s,review=review)
    f = next(f for f in r['findings'] if f['rep_id']==final['rep_id'] and f['metric']=='ascent_s')
    assert f['status']=='review' and f['delta']==pytest.approx(.5)
    assert final['rep_id'] not in f['reference_rep_ids']


def test_rejected_bad_pose_interpolation_and_camera_groups(tmp_path):
    s,review = source_and_review(tmp_path)
    review['exclusions']=[dict(rep_id=1,reason='wrong_subject')]
    s['extras'][1]['events_interpolated']=1
    s['extras'][1]['feature_reliability']='REVIEW_INTERPOLATED_EVENTS'
    review['comparison_groups']=[dict(group_id='before_cut',rep_ids=list(range(1,9))),
                                 dict(group_id='after_cut',rep_ids=list(range(9,17)))]
    r=assess(s,review=review)
    assert not r['records'][0]['eligible'] and not r['records'][1]['eligible']
    assert all(1 not in g['reference_rep_ids'] for g in r['references'])
    assert all(set(f['reference_rep_ids']).issubset(set(review['comparison_groups'][0 if f['rep_id']<9 else 1]['rep_ids'])) for f in r['findings'])
    review['comparison_groups'][1]['rep_ids'].append(1)
    with pytest.raises(ValueError,match='partition'): assess(s,review=review)


def test_review_identity_and_duplicate_exclusions_rejected(tmp_path):
    s,review=source_and_review(tmp_path)
    bad=dict(review,run_id='another')
    with pytest.raises(ValueError,match='another'):assess(s,review=bad)
    review['exclusions']=[dict(rep_id=1,reason='x')]*2
    with pytest.raises(ValueError,match='exclusion'):assess(s,review=review)


def test_gap_is_not_converted_to_normal_measurement(tmp_path):
    s,review=source_and_review(tmp_path)
    rep=s['extras'][-1]
    for frame in s['frames'][rep['start_frame']:rep['end_frame']]:
        frame['left_knee_observed_deg']=np.nan
    r=assess(s,review=review)
    assert not r['records'][-1]['eligible']
    assert all(f['status']=='unverified' for f in r['findings'] if f['rep_id']==rep['rep_id'])


def test_export_is_immutable_and_malformed_joins_rejected(tmp_path):
    s,review=source_and_review(tmp_path)
    cfg=tmp_path/'review.json';cfg.write_text(json.dumps(review))
    output=run(s['directory'],tmp_path/'aqa',review_config=cfg)
    assert (output/'quality_trends.png').is_file()
    assert json.loads((output/'aqa_manifest.json').read_text())['shared_inputs_unchanged']
    with pytest.raises(ValueError,match='outside'):run(s['directory'],s['directory']/'bad')
    p=s['directory']/'lunge_depth_assessment.csv'
    rows=list(csv.DictReader(p.open()))
    rows[0]['video_id']='wrong'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with pytest.raises(ValueError,match='Depth identity'):load_source(s['directory'])


def test_empty_repetitions_export_insufficient_evidence(tmp_path):
    s,review=source_and_review(tmp_path)
    s.update(repetitions=[],extras=[],depth=[])
    r=assess(s,review=review)
    assert r['accepted_repetitions']==0 and not r['findings']
    assert r['status']=='insufficient_comparison_evidence'


def test_video_feedback_does_not_expose_unfinished_cycle(tmp_path):
    from hyrox.exercises.sandbag_lunge_overlay import feedback_lines
    s,review=source_and_review(tmp_path)
    result=assess(s,review=review)
    first=result['records'][0]
    assert 'Awaiting' in ' '.join(feedback_lines(result,first['end_frame']-1))
    assert 'Ascent' in ' '.join(feedback_lines(result,first['end_frame']))
    assert 'Reference cycle' in ' '.join(feedback_lines(result,first['end_frame']))


def test_csv_depth_ids_join_and_run_review_cannot_override_abstention(tmp_path):
    s,review=source_and_review(tmp_path,1)
    s['depth'][0].update(depth_color='green',depth_source='mlp')
    r=assess(s,review=review)
    assert r['records'][0]['depth_color']=='green'
    assert r['records'][1]['depth_color']=='Unverified'
    assert all(r['depth_color']=='Unverified' for r in assess(s)['records'])
