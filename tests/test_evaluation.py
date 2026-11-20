"""Event evaluation must not inflate matches by reusing a prediction."""
import pytest
from hyrox.evaluation import match_events, event_metrics


def test_maximum_matching_avoids_nearest_neighbor_greedy_trap():
    assert match_events([0., .3], [.2, .5], .25) == [(0, 0), (1, 1)]


def test_maximum_matching_minimizes_error_and_preserves_original_indices():
    assert match_events([2., 1.], [1.2, 1.01, 2.02], .25) == [(1, 1), (0, 2)]


def test_one_prediction_cannot_match_twice_and_tolerance_is_inclusive():
    assert len(match_events([1., 1.1], [1.05], .1)) == 1
    assert match_events([1.], [1.25], .25) == [(0, 0)]
    assert not match_events([1.], [1.251], .25)


def test_empty_and_nonempty_denominators_and_counts():
    empty = event_metrics([], [], .25)
    assert empty['precision'] is None and empty['recall'] is None and empty['f1'] is None
    missed = event_metrics([1., 2.], [], .25)
    assert missed['precision'] is None and missed['recall'] == 0 and missed['f1'] == 0
    assert missed['false_negative'] == 2 and missed['count_error'] == -2
    extra = event_metrics([], [1.], .25)
    assert extra['precision'] == 0 and extra['recall'] is None


@pytest.mark.parametrize('refs,preds,tol', [([float('nan')], [], .25),
    ([], [float('inf')], .25), ([-1.], [], .25), ([], [], -.1)])
def test_invalid_input_is_not_silently_scored(refs, preds, tol):
    with pytest.raises(ValueError):
        match_events(refs, preds, tol)
