"""Exercise-independent, within-recording comparisons, not expert quality scores."""
from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Metric:
    key: str
    dimension: str
    unit: str
    definition: str
    floor: float
    relative_floor: float = 0.

    def __post_init__(self):
        if not self.key or not self.dimension or not self.definition or any(
            not math.isfinite(v) or v < 0 for v in (self.floor, self.relative_floor)
        ) or self.floor == 0:
            raise ValueError("Metric requires a definition and positive finite tolerance")


def compare(records, metrics, reference_ids, *, require_stability=True, min_reference=3):
    """Compare against explicit same-recording reference IDs, never a pooled dataset.

    Tolerance=max(engineering floor, relative floor, 3*1.4826*reference MAD).
    These tolerances select review candidates; they are not pass/fail technique limits.
    Unavailable evidence is not interpreted as either normal or abnormal.
    """
    ids = [r['rep_id'] for r in records]
    if len(ids) != len(set(ids)) or len(reference_ids) != len(set(reference_ids)):
        raise ValueError("Duplicate Rep IDs")
    if not set(reference_ids).issubset(ids) or min_reference < 3:
        raise ValueError("Invalid reference IDs/count")
    keys = [m.key for m in metrics]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate metric keys")
    output = []
    for metric in metrics:
        def available(row):
            obs = row['metrics'][metric.key]
            return (row['eligible'] and obs['value'] is not None
                    and math.isfinite(obs['value'])
                    and (not require_stability or obs['stable']))
        refs = [r for r in records if r['rep_id'] in reference_ids and available(r)]
        vals = np.array([r['metrics'][metric.key]['value'] for r in refs])
        center = float(np.median(vals)) if len(vals) else None
        mad = float(np.median(abs(vals-center))) if len(vals) else None
        tolerance = max(metric.floor, metric.relative_floor*abs(center), 3*1.4826*mad) if len(vals) else None
        for row in records:
            obs = row['metrics'][metric.key]
            status, reason = 'unverified', obs['reason']
            delta = None
            if not row['eligible']:
                reason = ';'.join(row['blocked_reasons'])
            elif not available(row):
                reason = obs['reason'] if obs['value'] is None else 'smoothing_sensitive_or_unavailable_variant'
            elif len(refs) < min_reference:
                reason = 'insufficient_independent_reference_reps'
            elif row['rep_id'] in reference_ids:
                status, reason = 'reference', 'descriptive_reference_not_expert_label'
            else:
                delta = float(obs['value']-center)
                status = 'review' if abs(delta) > tolerance else 'within_reference_band'
                reason = 'outside_descriptive_reference_band' if status == 'review' else 'no_detected_change_not_quality_pass'
            output.append(dict(rep_id=row['rep_id'], metric=metric.key, dimension=metric.dimension,
                               unit=metric.unit, value=obs['value'], reference_median=center,
                               reference_rep_ids=[r['rep_id'] for r in refs], delta=delta,
                               tolerance=tolerance, status=status, reason=reason,
                               coverage=obs['coverage'], stable=obs['stable'],
                               evidence_start_frame=obs['start_frame'], evidence_end_frame=obs['end_frame']))
    return output


def trends(records, metrics):
    """Nonoverlapping first/last groups and slopes are descriptors, never fatigue labels."""
    out = {}
    for m in metrics:
        rows = [r for r in records if r['eligible'] and r['metrics'][m.key]['stable']
                and r['metrics'][m.key]['value'] is not None]
        values = np.array([r['metrics'][m.key]['value'] for r in rows])
        item = dict(n=len(rows), unit=m.unit, first_ids=[], last_ids=[], first_median=None,
                    last_median=None, change=None, slope_per_rep=None)
        if len(rows) >= 6:
            first, last = float(np.median(values[:3])), float(np.median(values[-3:]))
            item.update(first_ids=[r['rep_id'] for r in rows[:3]], last_ids=[r['rep_id'] for r in rows[-3:]],
                        first_median=first, last_median=last, change=last-first,
                        slope_per_rep=float(np.polyfit([r['rep_id'] for r in rows], values, 1)[0]))
        out[m.key] = item
    return out


def definitions(metrics):
    return [asdict(m) for m in metrics]
