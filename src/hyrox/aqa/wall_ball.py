"""Wall Ball adapter: measured differences -> localized candidates for human review."""
from dataclasses import replace
import numpy as np

from ..feedback.wall_ball import Config, build_evidence, signals_for_side, value
from ..signals import smooth_finite_runs
from .core import Metric, compare, definitions, trends
from . import VERSION


def metric_definitions(fps):
    time_floor = max(.10, 2/fps)
    return [
        Metric('duration_s', 'rhythm', 's', 'Exclusive end minus start, divided by FPS.', max(.15, 2/fps), .15),
        Metric('start_to_bottom_s', 'rhythm', 's', 'Segmented start to detected bottom; may include receiving or boundary effects.', time_floor, .25),
        Metric('bottom_to_extension_s', 'rhythm', 's', 'Detected bottom to existing knee-extension proxy; not force or power.', time_floor, .25),
        Metric('post_extension_s', 'rhythm', 's', 'Extension proxy to exclusive rep end; not measured ball flight or catch.', time_floor, .25),
        Metric('pre_flexion_s', 'rhythm', 's', 'Rep start to sustained 10% knee-flexion progress; may include waiting, receiving and boundary effects.', time_floor, .25),
        Metric('flexion_to_bottom_s', 'rhythm', 's', 'Sustained 10% knee-flexion progress to bottom; an active-descent proxy, not annotated onset.', time_floor, .25),
        Metric('knee_range_deg', 'motion_range', 'deg', '95th minus 5th percentile of observed pixel-space knee angles in the cycle.', 8., .15),
        Metric('hip_range_deg', 'motion_range', 'deg', '95th minus 5th percentile of observed pixel-space hip angles in the cycle.', 8., .15),
        Metric('torso_excursion_deg', 'trunk_control', 'deg', '90th minus 10th percentile of unsigned projected torso lean during bottom-to-extension.', 5., .3),
        Metric('knee_hip_progress_gap', 'coordination', 'fraction', 'Mean absolute difference between knee and hip angle progress during ascent, each normalized to its own observed endpoint change.', .10),
        Metric('hip_minus_knee_peak_s', 'coordination', 's', 'Hip-extension speed-peak timestamp minus knee-extension speed-peak timestamp; not activation timing.', time_floor),
        Metric('wrist_minus_knee_peak_s', 'coordination', 's', 'Wrist-relative-height speed-peak timestamp minus knee-extension speed-peak timestamp; not release or elbow extension.', time_floor),
    ]


def observed_metric(x, start, end, function, *, minimum=.8, fps=30.):
    """Never fill missing data. Concentrated gaps also invalidate a feature."""
    a = np.asarray(x[start:end], float)
    ok = np.isfinite(a)
    coverage = float(ok.mean()) if len(a) else 0.
    from ..signals import finite_runs
    longest = max((b-a for a,b in finite_runs(~ok)), default=0)
    valid = len(a) >= 3 and coverage >= minimum and longest <= max(1, round(.10*fps))
    result = float(function(a[ok])) if valid else None
    if result is not None and not np.isfinite(result):
        result = None
    return dict(value=result, coverage=coverage, stable=result is not None,
                reason='observed' if result is not None else 'insufficient_or_fragmented_observations',
                start_frame=start, end_frame=end)


def progress_gap(knee, hip, bottom, extension, fps):
    """Angle-offset/scale normalization is not perspective correction. No DTW."""
    k, h = knee[bottom:extension+1], hip[bottom:extension+1]
    out = observed_metric(np.where(np.isfinite(k)&np.isfinite(h), 1., np.nan), 0, len(k), np.mean, fps=fps)
    out.update(start_frame=bottom, end_frame=extension+1)
    if out['value'] is None or len(k) < 5:
        out.update(value=None, stable=False)
        return out
    if not all(np.isfinite(v[:2]).all() and np.isfinite(v[-2:]).all() for v in (k,h)):
        return dict(out, value=None, stable=False, reason='missing_ascent_endpoint')
    pairs = np.isfinite(k)&np.isfinite(h)
    kp, hp = [], []
    for a, dest in ((k,kp),(h,hp)):
        lo, hi = float(np.mean(a[:2])), float(np.mean(a[-2:]))
        if hi-lo < 15.:
            return dict(out, value=None, stable=False, reason='insufficient_observed_extension_range')
        dest.extend((a[pairs]-lo)/(hi-lo))
    return dict(out, value=float(np.mean(abs(np.array(kp)-hp))), reason='observed_endpoint_normalized_progress')


def descent_progress_event(knee, start, bottom, fps, smooth_s):
    """Separate pre-flexion interval without moving any shared rep/event boundary."""
    a=np.asarray(knee[start:bottom+1],float)
    if len(a)<7 or not np.isfinite(a).all():return None
    a=smooth_finite_runs(a,fps,smooth_s)
    high,low=float(np.median(a[:3])),float(np.median(a[-3:]))
    if high-low<15:return None
    below=a <= high-.10*(high-low)
    # Three consecutive actual frames, with preceding support; no missing fill.
    for i in range(1,len(a)-2):
        if not below[i-1] and below[i:i+3].all():return start+i
    return None


def assess(run, *, view_reviewed=False, exclusions=None, reference_ids=None, comparison_groups=None):
    # Same preregistered measurement sensitivity settings as the earlier feedback pilot.
    settings = (.17, .23, .33)
    variants = [build_evidence(run, view_reviewed=view_reviewed, exclusions=exclusions,
                              config=replace(Config(), smooth_s=s))[0] for s in settings]
    base = variants[0]
    fps, side = run['fps'], run['frames'][0]['selected_side']
    raw = signals_for_side(run, side, Config())
    torso = np.array([value(e, f'{side}_torso_lean_deg') if int(f['pose_detected']) and all(
        np.isfinite(value(e,f'{side}_{j}_visibility')) and value(e,f'{side}_{j}_visibility') >= .7
        for j in ('shoulder','hip')) else np.nan for f,e in zip(run['frames'],run['extras'])])
    records = []
    for i, r in enumerate(base['repetitions']):
        start, bottom, extension, end = (r[k] for k in ('start_frame','bottom_frame','extension_frame','end_frame'))
        rec = dict(rep_id=r['rep_id'], start_frame=start, end_frame=end, bottom_frame=bottom,
                   extension_frame=extension, eligible=r['timing_eligible'],
                   blocked_reasons=r['blocked_reasons'], exclusion_reason=r['exclusion_reason'], metrics={})
        m=rec['metrics']
        for key,a,b in (('duration_s',start,end),('start_to_bottom_s',start,bottom),
                        ('bottom_to_extension_s',bottom,extension),('post_extension_s',extension,end)):
            m[key]=dict(value=(b-a)/fps,coverage=1.,stable=True,reason='defined_by_frozen_boundaries',start_frame=a,end_frame=b)
        crossings=[descent_progress_event(raw['knee'],start,bottom,fps,s) for s in settings]
        stable_crossing=all(v is not None for v in crossings) and np.ptp(crossings)<=2
        crossing=crossings[0]
        rec['flexion_proxy_frame']=crossing
        for key,a,b in (('pre_flexion_s',start,crossing),('flexion_to_bottom_s',crossing,bottom)):
            m[key]=dict(value=(b-a)/fps if crossing is not None else None,
                        coverage=float(np.isfinite(raw['knee'][start:bottom+1]).mean()),stable=bool(stable_crossing),
                        reason='stable_progress_crossing' if stable_crossing else 'missing_or_unstable_progress_crossing',
                        crossing_frames=crossings,start_frame=a if a is not None else start,end_frame=b if b is not None else bottom)
        for joint in ('knee','hip'):
            m[joint+'_range_deg']=observed_metric(raw[joint],start,end,lambda a:np.quantile(a,.95)-np.quantile(a,.05),fps=fps)
        m['torso_excursion_deg']=observed_metric(torso,bottom,extension+1,lambda a:np.quantile(a,.9)-np.quantile(a,.1),fps=fps)
        m['knee_hip_progress_gap']=progress_gap(raw['knee'],raw['hip'],bottom,extension,fps)
        for name, other in (('hip_minus_knee_peak_s','hip'),('wrist_minus_knee_peak_s','wrist')):
            measured=[]
            for v in variants:
                ev=v['repetitions'][i]['events']
                measured.append((ev[other]['frame']-ev['knee']['frame'])/fps if all(
                    ev[j]['status']=='measured_proxy' for j in (other,'knee')) else None)
            stable=all(v is not None for v in measured) and np.ptp(measured)<=2/fps+1e-10
            events=r['events']
            m[name]=dict(value=measured[0],coverage=min(events[other]['coverage'],events['knee']['coverage']),
                         stable=bool(stable),reason='stable_peak_proxy' if stable else 'smoothing_sensitive_or_unavailable_variant',
                         variants=dict(zip(map(str,settings),measured)), start_frame=bottom,end_frame=r['phase_search_end'])
        records.append(rec)
    by_id={r['rep_id']:r for r in records}
    if reference_ids is not None and (len(reference_ids)!=len(set(reference_ids)) or any(r not in by_id or not by_id[r]['eligible'] for r in reference_ids)):
        raise ValueError('Reference reps must exist and pass source eligibility checks')
    groups=comparison_groups if comparison_groups is not None else [dict(group_id='continuous_view',rep_ids=list(by_id))]
    members=[r for g in groups for r in g['rep_ids']]
    group_names=[g['group_id'] for g in groups]
    if (len(members)!=len(set(members)) or set(members)!=set(by_id) or len(group_names)!=len(set(group_names))
            or any(not isinstance(n,str) or not n.strip() for n in group_names)):
        raise ValueError('Comparison groups must uniquely partition all Rep IDs')
    metrics=metric_definitions(fps)
    methods={k:[] for k in ('duration_only','multi_feature','stable_multi_feature')}
    group_trends={};resolved_refs=[];resolved_groups=[]
    for group in groups:
        subset=[r for r in records if r['rep_id'] in group['rep_ids']]
        refs=([r['rep_id'] for r in subset if r['eligible']][:3] if reference_ids is None
              else [rid for rid in reference_ids if rid in group['rep_ids']])
        resolved_refs.extend(refs)
        resolved_groups.append(dict(group,reference_rep_ids=refs))
        for r in subset:r['comparison_group']=group['group_id']
        for name in methods:
            fs=compare(subset,metrics[:1] if name=='duration_only' else metrics,refs,require_stability=name!='multi_feature')
            methods[name].extend(dict(f,comparison_group=group['group_id']) for f in fs)
        group_trends[group['group_id']]=trends(subset,metrics)
    reference_ids=resolved_refs
    findings=methods['stable_multi_feature']
    cues=review_cues(records,findings,reference_ids,fps)
    return dict(version=VERSION,exercise='wall_ball',video_id=base['video_id'],run_id=base['run_id'],fps=fps,
                source_sha256=run['manifest']['raw_pose_metadata']['source_sha256'],input_sha256=run['hashes'],
                reference_rep_ids=reference_ids,reference_role='within_video_description_not_good_technique',
                comparison_groups=resolved_groups,group_trends=group_trends,
                view_reviewed=view_reviewed,definitions=definitions(metrics),records=records,findings=findings,
                ablations=methods,trends=next(iter(group_trends.values())) if len(groups)==1 else {},review_cues=cues,
                config=dict(smoothing_seconds=settings,min_visibility=.7,min_coverage=.8,
                            reference_mad_multiplier=3.,max_peak_spread_frames=2),
                quality_score=None,degradation_score=None,status='experimental_multidimensional_aqa_review',
                limitations=['No independent coordination/quality labels; candidate precision and coaching benefit are unknown.',
                             'Within-video consistency does not imply correct technique. Systematic errors may be missed.',
                             '2D temporal changes remain viewpoint-dependent; continuous identity/camera stability require review.',
                             'Unsigned torso lean does not identify forward flexion, spinal alignment or injury risk.',
                             'No automatic ball release/catch, force, fatigue, full-validity or expert quality claim.'])


def review_cues(records, findings, refs, fps):
    byid={r['rep_id']:r for r in records}
    cues=[]
    for f in findings:
        if f['status']!='review':continue
        rid,key=f['rep_id'],f['metric']
        common=dict(rep_id=rid,dimension=f['dimension'],metric=key,status='candidate_for_review',
                    evidence_start_s=f['evidence_start_frame']/fps,evidence_end_s=f['evidence_end_frame']/fps,
                    observation=f"{key}: {f['value']:.3f} {f['unit']}; reference median {f['reference_median']:.3f} {f['unit']} (Reps {','.join(map(str,f['reference_rep_ids']))}).",
                    source_url='https://www.crossfit.com/essentials/the-wall-ball')
        if f['dimension']=='rhythm':
            advice='Replay this interval alongside the reference. Check receiving time, interruptions and boundary placement before deciding whether the movement needs a tempo change.'
        elif f['dimension']=='trunk_control':
            advice='Check whether the trunk visibly changes orientation during the rise, or whether the view/pose changes. If confirmed as a repeated technique issue, review maintaining a stable torso through the leg drive.'
        elif f['dimension']=='coordination':
            advice='Review the rise and arm-motion transition side by side. If a separate arm-driven throw is visibly confirmed, review a coordinated leg/hip drive into the throw; these proxies alone cannot establish early release or weak leg drive.'
        else:
            advice='Check whether the movement range changes in the source video or whether tracking/viewpoint explains it. Use the separate reviewed depth assessment for depth validity.'
        common['review_action']=advice
        if key in ('duration_s','start_to_bottom_s') and refs:
            reference=min(f['reference_rep_ids'],key=lambda q:abs(byid[q]['metrics'][key]['value']-f['reference_median']))
            phase_keys=(('start_to_bottom_s','bottom_to_extension_s','post_extension_s') if key=='duration_s'
                        else ('pre_flexion_s','flexion_to_bottom_s'))
            if all(byid[q]['metrics'][k]['stable'] and byid[q]['metrics'][k]['value'] is not None
                   for q in (rid,reference) for k in phase_keys):
                deltas={k:byid[rid]['metrics'][k]['value']-byid[reference]['metrics'][k]['value'] for k in phase_keys}
                common.update(comparison_rep_id=reference,phase_differences_s=deltas,
                              largest_changed_interval=max(deltas,key=lambda k:abs(deltas[k])))
        cues.append(common)
    return cues
