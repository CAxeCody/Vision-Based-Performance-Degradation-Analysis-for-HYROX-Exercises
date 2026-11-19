"""One-to-one temporal event evaluation, independent of exercise detection."""
import math


def match_events(reference_s, predicted_s, tolerance_s):
    """Maximize matches, then minimize total absolute error within tolerance.

    Sorted dynamic programming avoids nearest-neighbor greedy collisions. Returned
    pairs index the original inputs; no prediction/reference can be reused.
    """
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    reference, predicted = list(reference_s), list(predicted_s)
    if any(not math.isfinite(t) or t < 0 for t in reference+predicted):
        raise ValueError("Event times must be finite and nonnegative")
    refs = sorted(enumerate(reference), key=lambda x: x[1])
    preds = sorted(enumerate(predicted), key=lambda x: x[1])
    # States: (number matched, total error, tuple of original-index pairs).
    table = [[(0, 0., ()) for _ in range(len(preds)+1)] for _ in range(len(refs)+1)]
    for i, (ri, rt) in enumerate(refs, 1):
        for j, (pi, pt) in enumerate(preds, 1):
            choices = [table[i-1][j], table[i][j-1]]
            error = abs(rt-pt)
            if error <= tolerance_s+1e-12:
                count, total, pairs = table[i-1][j-1]
                choices.append((count+1, total+error, pairs+((ri, pi),)))
            table[i][j] = max(choices, key=lambda s: (s[0], -s[1]))
    return list(table[-1][-1][2])


def event_metrics(reference_s, predicted_s, tolerance_s):
    pairs = match_events(reference_s, predicted_s, tolerance_s)
    tp = len(pairs)
    fp, fn = len(predicted_s)-tp, len(reference_s)-tp
    errors = [abs(reference_s[i]-predicted_s[j]) for i, j in pairs]
    return dict(reference_count=len(reference_s), predicted_count=len(predicted_s),
                true_positive=tp, false_positive=fp, false_negative=fn,
                count_error=len(predicted_s)-len(reference_s),
                precision=tp/len(predicted_s) if predicted_s else None,
                recall=tp/len(reference_s) if reference_s else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                matched_mae_s=sum(errors)/tp if tp else None,
                matched_max_error_s=max(errors) if errors else None)
