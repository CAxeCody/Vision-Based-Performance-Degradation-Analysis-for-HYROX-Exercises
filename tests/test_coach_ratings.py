"""Artificial votes exercise the intake only. No athlete ratings are supplied by these tests."""
from copy import deepcopy

import pytest

from evaluate_wall_ball_coaching_review import evaluate
from hyrox.aqa.coach_report import review_row


@pytest.fixture
def template():
    assessment = dict(video_id='test-video', run_id='test-shared-run')
    rows = []
    for rep, visual in enumerate(('conditional_correction', 'observation', 'abstention'), start=2):
        plan = dict(rep_id=rep, reference_rep_id=1)
        for arm, kind in [('measured_explanation', 'measurement'), ('local_visual_suggestion', visual)]:
            cue = 'Fixture cue' if kind == 'conditional_correction' else ''
            item = dict(feedback_type=kind, evidence_source='test source', review_status='test')
            record = review_row(assessment, 'test-report', plan, arm, item, observation='Fixture claim', action=cue)
            rows.append({k:str(v) for k,v in record.items()})
    return rows


def test_no_reviews_have_coverage_and_no_human_acceptance(template):
    s = evaluate(template, [])
    arm = s['by_planned_arm']['local_visual_suggestion']
    assert s['rated_rows'] == 0 and s['reviewer'] is None and s['coaching_benefit'] is None
    assert arm['selected'] == 3 and arm['correction_fraction_of_selected'] == 1 / 3
    assert arm['supported_corrections']['unanswered'] == 1
    assert arm['supported_corrections']['yes_fraction_of_decisive'] is None
    assert s['by_planned_arm']['measured_explanation']['ratings']['actionable']['eligible'] == 0


def test_partial_opinions_separate_support_of_an_observation_from_support_of_a_cue(template):
    corrected = dict(template[1], reviewer='Software fixture', reviewer_qualification='fixture',
                     supported=' No ', specific='yes', actionable='UNCERTAIN', unnecessary_correction='yes')
    observed = dict(template[3], reviewer='software fixture', supported='yes')
    result = evaluate(template, [observed, corrected])
    arm = result['by_planned_arm']['local_visual_suggestion']
    assert result['rated_rows'] == 2 and result['self_reported_experience'] == ['fixture']
    assert arm['ratings']['supported']['yes_fraction_of_decisive'] == .5
    assert arm['supported_corrections']['yes_fraction_of_decisive'] == 0
    assert arm['ratings']['actionable']['uncertain'] == 1
    assert arm['ratings']['actionable']['yes_fraction_of_decisive'] is None
    assert arm['ratings']['unnecessary_correction']['yes_fraction_of_decisive'] == 1
    assert result['by_planned_arm']['measured_explanation']['ratings']['supported']['unanswered'] == 3


@pytest.mark.parametrize('alteration', [
    {'observation':'Different movement'}, {'coach_report_id':'different report'},
    {'correction_offered':'True'}, {'unnecessary_correction':'no'}, {'specific':'probably'},
    {'supported':'yes', 'reviewer':''},
])
def test_untraceable_or_inapplicable_vote_is_rejected(template, alteration):
    row = dict(template[3], reviewer='Software fixture')
    row.update(alteration)
    with pytest.raises(ValueError):
        evaluate(template, [row])


def test_duplicate_rater_rows_or_mixed_raters_are_rejected(template):
    a = dict(template[1], reviewer='Tester A', supported='yes')
    b = dict(template[3], reviewer='Tester B', supported='no')
    for rows in ([a, a], [a, b]):
        with pytest.raises(ValueError):
            evaluate(template, rows)


def test_incomplete_pair_and_already_rated_template_fail(template):
    with pytest.raises(ValueError):
        evaluate(template[:-1], [])
    changed = deepcopy(template)
    changed[1]['supported'] = 'yes'
    with pytest.raises(ValueError):
        evaluate(changed, [])
