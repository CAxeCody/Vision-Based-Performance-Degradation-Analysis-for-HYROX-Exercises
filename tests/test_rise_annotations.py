import pytest

from evaluate_wall_ball_rise import compare_raters, discrepancy, read_rater, summarize


def example():
    identity = dict(case_id='case1', rep_id=1, role='target', source_sha256='clip',
                    source_group_id='clip-group', original_sha256='source', case_fingerprint='f', source_pts_sha256='pts')
    cases = {'case1':dict(identity=identity, packet_id='test', start=1, end=4, pts=[20,20.03,20.07,20.1])}
    row = dict(identity, review_packet_id='test', manifest_digest='digest', reviewer='test-rater',
               provenance='human_visual_annotation', predictions_seen=False,
               events=dict(rise_onset=dict(status='observed',frame_interval=[1,2]),
                           arm_rise=dict(status='uncertain',frame_interval=None)))
    return cases,row


def test_annotation_keeps_original_clock_and_uncertainty():
    cases,row = example()
    _, found, excluded = read_rater([row], cases, 'digest')
    assert not excluded
    assert found['case1','rise_onset']['time_s'] == [20.03,20.07]
    assert found['case1','arm_rise']['time_s'] is None
    row['predictions_seen'] = True
    assert read_rater([row], cases, 'digest')[1:] == ({},['case1'])


@pytest.mark.parametrize('field,value', [('frame_interval',[3,4]),('frame_interval',[3,2]),('status','unlabeled')])
def test_outside_context_and_invalid_brackets_are_rejected(field,value):
    cases,row = example()
    row['events']['rise_onset'][field] = value
    with pytest.raises(ValueError):
        read_rater([row],cases,'digest')


def test_packet_identity_and_repeated_cases_checked():
    cases,row = example()
    with pytest.raises(ValueError, match='Duplicate'):
        read_rater([row,row],cases,'digest')
    with pytest.raises(ValueError, match='another packet'):
        read_rater([row],cases,'wrong')
    row['source_sha256']='other'
    with pytest.raises(ValueError,match='identity'):
        read_rater([row],cases,'digest')


def test_agreement_reports_observability_and_paired_denominators():
    cases,row = example()
    _, a, _ = read_rater([row],cases,'digest')
    row['events']['rise_onset']['frame_interval']=[2,3]
    row['events']['arm_rise']['status']='not_visible'
    _, b, _ = read_rater([row],cases,'digest')
    result = compare_raters(a,b)
    assert result['rise_onset']['intervals']['interval_gap_s'] == 0
    assert result['rise_onset']['intervals']['abs_midpoint_s'] == pytest.approx(.035)
    assert result['arm_rise']['intervals']['paired'] == 0
    assert result['arm_rise']['status_pairs'] == {'uncertain/not_visible':1}
    assert summarize([None])['coverage'] == 0
    assert summarize([])['coverage'] is None
    assert discrepancy([2,3],[1,1.5])['signed_midpoint_s'] == pytest.approx(1.25)
