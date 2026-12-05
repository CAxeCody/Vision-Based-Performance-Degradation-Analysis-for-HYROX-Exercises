"""The paired review should rate what actually reached the athlete."""
import csv
from copy import deepcopy
from html import unescape

import pytest

from hyrox.aqa.coach_report import visual_item, write_report
from hyrox.aqa.receiving_feedback import present_receiving
from test_coach_receiving_feedback import case_note, proposal


def example():
    plan = dict(rep_id=3, reference_rep_id=1, target_start_frame=10, target_end_frame=30,
                reference_start_frame=0, reference_end_frame=10, fps=10,
                observation='The measured interval changed.', facts=[])
    record = dict(rep_id=3, start_frame=10, end_frame=30, eligible=True, exclusion_reason='')
    assessment = dict(video_id='fixture-clip', run_id='fixture-shared-run', fps=10, records=[record])
    return plan, assessment


def render(tmp_path, plans, assessment, outcomes, status='disabled'):
    out = tmp_path / 'report-instance'
    out.mkdir()
    write_report(out, assessment, [], plans, [], outcomes, tmp_path / 'source.mp4',
                 model_status=status, export_review=True)
    page = unescape((out/'report.html').read_text(encoding='utf8'))
    with (out/'coaching_review_blank.csv').open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream)), page


def test_saved_dense_replay_has_provenance_and_no_rateable_correction(tmp_path):
    plan, assessment = example()
    outcome = present_receiving([plan], [], {3:case_note()})
    original = deepcopy(outcome)
    (measured, visual), page = render(tmp_path, [plan], assessment, outcome)
    assert outcome == original
    assert measured['feedback_type'] == 'measurement'
    assert visual['feedback_type'] == 'observation' and visual['evidence_source'] == 'saved_dense_frames'
    assert [measured['condition'], visual['condition']] == ['measured_explanation', 'local_visual_suggestion']
    assert visual['actionable'] == visual['unnecessary_correction'] == 'not_applicable'
    assert visual['supported'] == visual['specific'] == visual['reviewer'] == ''
    assert visual['correction_offered'] == 'False' and visual['action'] == ''
    assert visual['observation'] in page and visual['next_check'] in page
    assert 'Saved dense frame review' in page and 'The sparse selector used' not in page
    assert visual['report_link'] == 'report.html#comparison-3' and 'id="comparison-3"' in page
    assert visual['coach_report_id'] == 'report-instance' and visual['run_id'] == 'fixture-shared-run'


def test_interpretable_ascent_marker_survives_unresolved_receipt(tmp_path):
    plan, assessment = example()
    note = dict(case_note(), state='unresolved', receipt=None, bend=None, player_intervals_s={},
                ascent=dict(observation='Only the body marker can be located.',
                            markers={'rise_settled':dict(label='Near upright', time_s=[1.5, 1.8])},
                            replay_s=[1.1, 2.1]))
    outcome = present_receiving([plan], [], {3:note})
    (_, visual), page = render(tmp_path, [plan], assessment, outcome)
    assert visual['feedback_type'] == 'observation'
    assert visual['ascent_observation'] == note['ascent']['observation'] and visual['ascent_observation'] in page


@pytest.mark.parametrize('status, result, expected', [
    ('disabled', None, 'disabled'),
    ('failed', None, 'failed'),
    ('completed_with_withheld_responses', None, 'no_result'),
    ('completed_with_withheld_responses', {'rep_id':3, 'status':'withheld', 'screen':{'accepted':False}}, 'withheld'),
    ('completed_with_withheld_responses', {'rep_id':3, 'status':'failed', 'error':'private error'}, 'failed'),
])
def test_missing_and_failed_visual_opportunities_are_retained(tmp_path, status, result, expected):
    plan, assessment = example()
    (measured, visual), page = render(tmp_path, [plan], assessment, [result] if result else [], status)
    assert measured['feedback_type'] == 'measurement'
    assert visual['feedback_type'] == 'unavailable' and visual['evidence_source'] == 'none'
    assert visual['review_status'] == expected and visual['correction_offered'] == 'False'
    assert all(visual[k] == 'not_applicable' for k in ('supported', 'specific', 'actionable', 'unnecessary_correction'))
    assert 'private error' not in page and 'The sparse selector used' not in page


@pytest.mark.parametrize('with_dense', [False, True])
def test_visible_sparse_cue_can_be_rated_with_or_without_dense_evidence(tmp_path, with_dense):
    plan, assessment = example()
    notes = {3:case_note()} if with_dense else {}
    outcome = present_receiving([plan], [proposal('visible_trunk_change')], notes)
    (_, visual), page = render(tmp_path, [plan], assessment, outcome, 'completed')
    assert visual['feedback_type'] == 'conditional_correction' and visual['correction_offered'] == 'True'
    assert visual['action'] == outcome[0]['screen']['action'] and visual['action'] in page
    assert visual['actionable'] == visual['unnecessary_correction'] == ''
    assert visual['evidence_source'] == ('sparse_and_saved_dense' if with_dense else 'sparse_selector')
    assert 'The sparse selector used' in page
    assert ('Saved dense reviews use' in page) == with_dense


def test_suppressed_selector_claim_is_not_counted_as_a_displayed_correction():
    plan, _ = example()
    sparse = present_receiving([plan], [proposal('extra_reset_after_catch')], {})[0]
    assert visual_item(sparse, 'completed')['feedback_type'] == 'abstention'
    assert visual_item(sparse, 'completed')['evidence_source'] == 'sparse_selector'
    dense = present_receiving([plan], [proposal('extra_reset_after_catch')], {3:case_note()})[0]
    assert visual_item(dense, 'completed')['evidence_source'] == 'saved_dense_frames'
    assert dense['raw_selector_pattern'] == 'extra_reset_after_catch'
    assert visual_item(dense, 'completed')['feedback_type'] == 'observation'


def test_negative_comparison_is_distinguishable_from_an_unreadable_sequence(tmp_path):
    plan, assessment = example()
    output = proposal('no_clear_difference')
    output['screen']['action'] = None
    (_, visual), _ = render(tmp_path, [plan], assessment, [output], 'completed')
    assert visual['feedback_type'] == 'no_clear_difference'
    assert visual['supported'] == '' and visual['unnecessary_correction'] == 'not_applicable'


def test_review_with_neither_receiving_nor_ascent_marker_abstains():
    plan, _ = example()
    note = dict(case_note(), state='unresolved', receipt=None, bend=None, player_intervals_s={})
    outcome = present_receiving([plan], [], {3:note})[0]
    assert visual_item(outcome, 'disabled')['feedback_type'] == 'abstention'
    note['player_intervals_s'] = {'bend':[1.2,1.3]}
    outcome = present_receiving([plan], [], {3:note})[0]
    assert visual_item(outcome, 'disabled')['feedback_type'] == 'observation'


def test_wrong_person_withholds_movement_comparison_from_both_channels(tmp_path):
    plan, assessment = example()
    outcome = present_receiving([plan], [], {3:dict(case_note(), state='detection_error')})
    (measured, visual), page = render(tmp_path, [plan], assessment, outcome)
    assert {measured['feedback_type'], visual['feedback_type']} == {'detection_error'}
    assert measured['observation'] == '' and plan['observation'] not in page
    assert visual['evidence_source'] == 'saved_dense_frames' and 'Detection error' in page
    assert all(row['correction_offered'] == 'False' and row['supported'] == 'not_applicable'
               for row in (measured, visual))


def test_standalone_html_and_existing_review_sheet(tmp_path):
    plan, assessment = example()
    standalone = tmp_path/'html-only'
    standalone.mkdir()
    write_report(standalone, assessment, [], [plan], [], [], tmp_path/'source.mp4')
    assert not (standalone/'coaching_review_blank.csv').exists()
    assert 'href="coaching_review_blank.csv"' not in (standalone/'report.html').read_text(encoding='utf8')
    existing = tmp_path/'coaching_review_blank.csv'
    existing.write_bytes(b'existing reviewer work')
    with pytest.raises(FileExistsError):
        write_report(tmp_path, assessment, [], [plan], [], [], tmp_path/'source.mp4', export_review=True)
    assert existing.read_bytes() == b'existing reviewer work' and not (tmp_path/'report.html').exists()
