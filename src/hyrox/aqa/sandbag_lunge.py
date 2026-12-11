"""Lunge adapter for the shared descriptive AQA comparison engine.

No learned overall score, pass/fail technique limits, or fatigue inference.
All comparisons stay within an explicitly reviewed continuous view and front leg.
"""
import math
import numpy as np
from .core import Metric, compare, trends, definitions
from ..signals import finite_runs, smooth_finite_runs

VERSION = 'lunge_aqa_v1'


def metric_definitions(fps):
    time_floor = max(.10, 2 / fps)
    return [
        Metric('duration_s', 'rhythm', 's', 'Frozen half-open cycle duration.', time_floor, .20),
        Metric('descent_s', 'rhythm', 's', 'Frozen start to bottom.', time_floor, .20),
        Metric('ascent_s', 'rhythm', 's', 'Frozen bottom to extension; not force or power.', time_floor, .20),
        Metric('leading_knee_range_deg', 'motion_range', 'deg',
               '95th minus 5th percentile of observed leading-knee pixel angles.', 8., .15),
        Metric('torso_excursion_deg', 'trunk_control', 'deg',
               '90th minus 10th percentile of observed leading-side unsigned torso lean.', 5., .25),
    ]


def observed(values, start, end, fps, low, high, floor):
    a = np.asarray(values[start:end], float)
    good = np.isfinite(a)
    coverage = float(good.mean()) if len(a) else 0.
    longest = max((b-a for a,b in finite_runs(~good)), default=0)
    valid = len(a) >= 3 and coverage >= .8 and longest <= max(1, int(.10*fps))
    value = float(np.quantile(a[good], high)-np.quantile(a[good], low)) if valid else None
    variants = []
    if valid:
        for window in (.17, .23, .33):
            smoothed = smooth_finite_runs(a, fps, window)[good]
            if np.isfinite(smoothed).all():
                variants.append(float(np.quantile(smoothed, high)-np.quantile(smoothed, low)))
    stable = bool(value is not None and len(variants) == 3 and np.ptp([value]+variants) <= floor)
    return dict(value=value, coverage=coverage, stable=stable,
                reason='observed_stable' if stable else 'fragmented_missing_or_smoothing_sensitive',
                start_frame=start, end_frame=end)


def assess(source, *, review=None):
    """Consume validated, frozen exports. Review config is attributed and run-bound."""
    manifest = source['manifest']
    fps = manifest['raw_pose_metadata']['fps']
    review = review or {}
    if review:
        if (review.get('video_sha256'), review.get('run_id')) != (
                manifest['raw_pose_metadata']['source_sha256'], manifest['run_id']):
            raise ValueError('Review belongs to another video/run')
        if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip() or type(review.get('view_reviewed')) is not bool:
            raise ValueError('Attributed boolean view review required')
    reviewed = review.get('view_reviewed') is True
    reps = source['repetitions']
    ids = [r['rep_id'] for r in reps]
    groups = review.get('comparison_groups', [dict(group_id='continuous_view', rep_ids=ids)])
    members = [rid for g in groups for rid in g['rep_ids']]
    names = [g['group_id'] for g in groups]
    if (any(type(rid) is not int for rid in members) or len(members) != len(set(members))
            or set(members) != set(ids) or len(names) != len(set(names))
            or any(not isinstance(n, str) or not n.strip() for n in names)):
        raise ValueError('Comparison groups must uniquely partition all Rep IDs')
    exclusions = {}
    for r in review.get('exclusions', []):
        rid = r['rep_id']
        if type(rid) is not int or rid not in ids or rid in exclusions or not isinstance(r.get('reason'), str) or not r['reason'].strip():
            raise ValueError('Invalid attributed exclusion')
        exclusions[rid] = r['reason']
    extras = {r['rep_id']:r for r in source['extras']}
    depths = {int(r['rep_id']):r for r in source['depth']}
    metrics = metric_definitions(fps)
    records = []
    for rep in reps:
        rid = rep['rep_id']; extra = extras[rid]
        start, end, bottom, extension = [extra[k] for k in ('start_frame','end_frame','bottom_frame','extension_frame')]
        side = extra['leading_leg']
        blocked = []
        if not reviewed: blocked.append('subject_and_continuous_view_not_reviewed')
        if rid in exclusions: blocked.append(exclusions[rid])
        if extra['feature_reliability'] != 'OK': blocked.append(extra['feature_reliability'])
        if side not in ('left','right'): blocked.append('unknown_leading_leg')
        bilateral = [np.asarray([f[s+'_knee_observed_deg'] for f in source['frames'][start:end]]) for s in ('left','right')]
        coverage = min(float(np.isfinite(a).mean()) for a in bilateral)
        fragmented = any(max((b-a for a,b in finite_runs(~np.isfinite(v))), default=0) > max(1,int(.10*fps)) for v in bilateral)
        if coverage < .8 or fragmented: blocked.append('insufficient_bilateral_observations')
        measurements = {}
        for key, a, b in [('duration_s',start,end),('descent_s',start,bottom),('ascent_s',bottom,extension)]:
            measurements[key] = dict(value=(b-a)/fps, coverage=coverage,
                stable=extra['events_interpolated'] == 0, reason='frozen_boundaries', start_frame=a, end_frame=b)
        for key, suffix, low, high, floor in [
                ('leading_knee_range_deg','knee_observed_deg',.05,.95,8.),
                ('torso_excursion_deg','torso_lean_deg',.10,.90,5.)]:
            values = [f[side+'_'+suffix] for f in source['frames']] if side in ('left','right') else [math.nan]*len(source['frames'])
            measurements[key] = observed(values,start,end,fps,low,high,floor)
        depth = depths.get(rid)
        depth_color = depth['depth_color'] if depth else 'Unverified'
        # A run-level review never overrides an unavailable/unreviewed depth decision.
        if not reviewed or rid in exclusions or blocked: depth_color = 'Unverified'
        records.append(dict(rep_id=rid, start_frame=start,end_frame=end,bottom_frame=bottom,
            extension_frame=extension,leading_leg=side,eligible=not blocked,blocked_reasons=blocked,
            depth_color=depth_color,depth_source=depth['depth_source'] if depth_color != 'Unverified' else 'unavailable',
            overall_validity='unverified',metrics=measurements))
    findings, group_trends, resolved = [], {}, []
    for group in groups:
        for side in ('left','right'):
            subset = [r for r in records if r['rep_id'] in group['rep_ids'] and r['leading_leg']==side]
            refs = [r['rep_id'] for r in subset if r['eligible']][:3]
            name = group['group_id']+':'+side
            resolved.append(dict(group_id=group['group_id'],leading_leg=side,reference_rep_ids=refs))
            findings.extend(dict(f,comparison_group=group['group_id'],leading_leg=side)
                            for f in compare(subset,metrics,refs))
            group_trends[name] = trends(subset,metrics)
            for item in group_trends[name].values():
                first = item['first_median']
                item['relative_change'] = item['change']/abs(first) if first is not None and abs(first)>1e-8 else None
    # Unknown leg still has explicit unverified findings, rather than disappearing.
    unknown = [r for r in records if r['leading_leg']=='unknown']
    findings.extend(dict(f,comparison_group=None,leading_leg='unknown') for f in compare(unknown,metrics,[]))
    bilateral = []
    for group in groups:
        for metric in metrics:
            sides = {s:[r for r in records if r['rep_id'] in group['rep_ids'] and r['eligible']
                        and r['leading_leg']==s and r['metrics'][metric.key]['stable']
                        and r['metrics'][metric.key]['value'] is not None] for s in ('left','right')}
            enough = all(len(v)>=3 for v in sides.values())
            medians = {s:float(np.median([r['metrics'][metric.key]['value'] for r in v])) if enough else None for s,v in sides.items()}
            bilateral.append(dict(comparison_group=group['group_id'],metric=metric.key,unit=metric.unit,
                left_rep_ids=[r['rep_id'] for r in sides['left']],right_rep_ids=[r['rep_id'] for r in sides['right']],
                left_median=medians['left'],right_median=medians['right'],
                right_minus_left=medians['right']-medians['left'] if enough else None,
                status='descriptive_difference' if enough else 'insufficient_evidence'))
    eligible = sum(r['eligible'] for r in records)
    return dict(version=VERSION,exercise='sandbag_lunge',video_id=manifest['video_id'],run_id=manifest['run_id'],fps=fps,
        source_sha256=manifest['raw_pose_metadata']['source_sha256'],view_reviewed=reviewed,
        status='descriptive_review_available' if any(f['status'] in ('review','within_reference_band') for f in findings) else 'insufficient_comparison_evidence',
        accepted_repetitions=len(records),eligible_repetitions=eligible,records=records,findings=findings,
        definitions=definitions(metrics),comparison_groups=groups,references=resolved,group_trends=group_trends,
        bilateral_comparisons=bilateral,quality_score=None,degradation_score=None,
        reference_role='first_three_eligible_same_front_leg_within_reviewed_view; not expert quality labels',
        limitations=['Detected complete cycles only; true repetition recall is unknown for this run.',
                    '2D angles and leading-leg proxies are viewpoint dependent.',
                    'Engineering review bands are not validated technique limits.',
                    'No physiological fatigue, physical contact, or full-validity certification.',
                    'Depth model generalization and AQA candidate accuracy are not independently established.'])
