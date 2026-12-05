"""Observable event intervals for AQA review, separate from rep/feature schemas.

Coordinates, event proposals and model outputs are not independent quality labels.
The timing of a visible transition is not evidence that an athlete needs correction.
"""
import math
import re
import hashlib
import json

VERSION = 'wall_ball_event_review_v3'
EVENTS = ('receive', 'descent', 'bottom', 'rise_settled', 'arm_rise', 'release')
ROLES = ('target', 'reference')
EVENT_DEFINITIONS = {
    'receive': 'Transition from returning ball separate from hands to visibly supported/controlled in the hands.',
    'descent': 'Start of sustained lowering of the hips/knee bending into this squat, not a wrist movement.',
    'bottom': 'Lowest-position interval or downward-to-upward reversal of this squat.',
    'rise_settled': 'Body reaches its near-upright position after this squat; this is not proof of anatomical full extension.',
    'arm_rise': 'Start of upward arm/ball action toward the throw; do not confuse receiving the ball with throwing.',
    'release': 'Transition from ball visibly supported in the hands to ball separated and moving away upward.',
}


def _integer(x):
    return type(x) is int


def case_fingerprint(case):
    return hashlib.sha256(json.dumps({k:case[k] for k in ('case_id','source_group_id','plan','media')},
        sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def context_windows(plan, frame_count, *, pre_s=1.5, post_s=.15):
    """Same expanded observable context for every visual arm; rep boundaries stay fixed."""
    fps = plan['fps']
    if not _integer(frame_count) or frame_count < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid video timebase')
    if any(not math.isfinite(x) or x < 0 for x in (pre_s, post_s)):
        raise ValueError('Context durations must be finite and nonnegative')
    windows = {}
    for role in ROLES:
        start, end = plan[role+'_start_frame'], plan[role+'_end_frame']
        if not all(_integer(x) for x in (start,end)) or not 0 <= start < end <= frame_count:
            raise ValueError('Rep bounds must be valid half-open frame intervals')
        a,b = max(0,start-round(pre_s*fps)),min(frame_count,end+round(post_s*fps))
        windows[role] = dict(start_frame=a,end_frame=b,rep_start_frame=start,rep_end_frame=end,
            pre_context_truncated=a>start-round(pre_s*fps),post_context_truncated=b<end+round(post_s*fps))
    return windows


def empty_response(rep_id):
    return dict(rep_id=rep_id,**{role:dict(view_status='unclear',upright_ball_held_cells=[],
        events={e:dict(status='uncertain',before_cell=None,after_cell=None) for e in EVENTS}) for role in ROLES})


def response_schema(plan,media):
    props={'rep_id':dict(type='integer',const=plan['rep_id'])}
    for role in ROLES:
        cells=list(media[role+'_cells'])
        locator=dict(type=['string','null'],enum=[None,*cells])
        event=dict(type='object',properties=dict(status=dict(type='string',enum=['observed','not_visible','uncertain']),
            before_cell=locator,after_cell=locator),required=['status','before_cell','after_cell'],additionalProperties=False)
        rp=dict(view_status=dict(type='string',enum=['usable','occluded','wrong_person','unclear']),
            upright_ball_held_cells=dict(type='array',items=dict(type='string',enum=cells),maxItems=12),
            events=dict(type='object',properties={e:event for e in EVENTS},required=list(EVENTS),additionalProperties=False))
        props[role]=dict(type='object',properties=rp,required=list(rp),additionalProperties=False)
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)


def validate_media(plan,media):
    """Reject forged identities, duplicate frames and inconsistent source timing."""
    if media.get('rep_id')!=plan['rep_id'] or media.get('reference_rep_id')!=plan['reference_rep_id']:
        raise ValueError('Event media/rep identity mismatch')
    if media.get('source_sha256')!=plan.get('source_sha256') or not re.fullmatch('[a-f0-9]{64}',str(media.get('source_sha256',''))):
        raise ValueError('Event source identity mismatch')
    for role in ROLES:
        mapping=media[role+'_cells'];window=media['windows'][role]
        frames=list(mapping.values())
        if (not frames or any(not _integer(f) for f in frames) or frames!=sorted(set(frames))
                or any(not window['start_frame']<=f<window['end_frame'] for f in frames)):
            raise ValueError('Event frames must be unique, ordered and inside their context window')
        stamps=[media['frame_timestamps_s'].get(str(f)) for f in frames]
        if (any(type(t) not in (int,float) or not math.isfinite(t) or t<0 for t in stamps)
                or any(b<=a for a,b in zip(stamps,stamps[1:]))):
            raise ValueError('Event timestamps must be finite and strictly increasing')


def interval_difference(later,earlier):
    """Conservative signed difference; overlapping uncertainty is not a resolved delay."""
    if later is None or earlier is None:return None
    return [later[0]-earlier[1],later[1]-earlier[0]]


def screen_events(plan,response,media):
    """Structural/temporal checks only. A passed check does not validate visual perception."""
    validate_media(plan,media)
    if not isinstance(response,dict) or set(response)!={'rep_id',*ROLES}:
        return dict(accepted=False,errors=['Invalid top-level fields'])
    if not _integer(response['rep_id']) or response['rep_id']!=plan['rep_id']:
        return dict(accepted=False,errors=['Wrong rep identity'])
    result={};errors=[]
    for role in ROLES:
        r=response[role];mapping=media[role+'_cells'];cells=list(mapping)
        if not isinstance(r,dict) or set(r)!={'view_status','upright_ball_held_cells','events'}:
            errors.append(role+': invalid role fields');continue
        if r['view_status'] not in ('usable','occluded','wrong_person','unclear'):
            errors.append(role+': invalid view status');continue
        if not isinstance(r['events'],dict) or set(r['events'])!=set(EVENTS):
            errors.append(role+': invalid events');continue
        held=r['upright_ball_held_cells']
        if (not isinstance(held,list) or any(not isinstance(c,str) or c not in mapping for c in held)
                or len(set(held))!=len(held) or len(held)>12):
            errors.append(role+': invalid upright/held citations');continue
        events={}
        for name,event in r['events'].items():
            if (not isinstance(event,dict) or set(event)!={'status','before_cell','after_cell'}
                    or event.get('status') not in ('observed','not_visible','uncertain')):
                errors.append(role+': invalid '+name);continue
            a,b=event['before_cell'],event['after_cell']
            if event['status']!='observed':
                if a is not None or b is not None:errors.append(role+': unresolved event must not invent a locator')
                events[name]=dict(status=event['status'],frame_interval=None,time_interval_s=None)
                continue
            if not isinstance(a,str) or not isinstance(b,str) or a not in mapping or b not in mapping:
                errors.append(role+': foreign event cells');continue
            if cells.index(a)>=cells.index(b):
                errors.append(role+': event needs ordered before/after evidence');continue
            # An event may span occluded samples; keep its full uncertainty width.
            frames=[mapping[a],mapping[b]]
            times=[media['frame_timestamps_s'][str(f)] for f in frames]
            if r['view_status']!='usable':
                errors.append(role+': observed event requires usable view');continue
            events[name]=dict(status='observed',frame_interval=frames,time_interval_s=times,
                uncertainty_width_s=times[1]-times[0],evidence_cells=[a,b],provenance='local_vision_model_prediction')
        if len(events)==len(EVENTS):
            # Receiving can precede OR overlap descent. Arm action may overlap rise.
            # Reject only impossible *resolved* orderings, not legitimate overlap.
            for first,second in [('descent','bottom'),('bottom','rise_settled'),('bottom','release'),
                                 ('arm_rise','release'),('receive','release')]:
                x,y=events[first]['time_interval_s'],events[second]['time_interval_s']
                if x is not None and y is not None and x[0]>y[1]:
                    errors.append(role+': impossible order '+first+' after '+second)
            result[role]=dict(view_status=r['view_status'],events=events,
                upright_ball_held_frames=sorted(mapping[c] for c in held),
                receive_to_descent_interval_s=interval_difference(events['descent']['time_interval_s'],events['receive']['time_interval_s']),
                settled_rise_to_arm_interval_s=interval_difference(events['arm_rise']['time_interval_s'],events['rise_settled']['time_interval_s']))
    if errors:return dict(accepted=False,errors=errors)
    return dict(accepted=True,errors=[],roles=result,mechanical_check_is_accuracy=False,
        interpretation='Predicted observable events only; no expert quality or validity label.')


def observable_summary(checked,media,*,minimum_resolved_separation_s=.20):
    """Produce checkable observations, with no automatic movement correction.

    0.20 s is a reporting resolution for this prototype, not an ideal technique
    threshold. A hold/reset can be intentional. Compare signed interval ranges.
    """
    if not checked.get('accepted'):
        return dict(status='withheld',observations=[],action=None,reason='Event response failed checks')
    role=checked['roles']['target']
    if role['view_status']=='wrong_person':
        return dict(status='detection_error',observations=[],action=None,reason='Exclude identity-mismatched interval')
    observations=[]
    coarse=checked.get('estimator_kind')=='single_frame_posture_transitions'
    titles={
        'receiving': 'Apparent ball-hand overlap to visibly bent posture' if coarse else 'Receiving to descent',
        'rise_arm': 'Near-upright posture to hands above the head' if coarse else 'Near-upright position to arm rise',
    }
    for key,a,b,title in [
        ('receiving','receive','descent','Receiving to descent'),
        ('rise_arm','rise_settled','arm_rise','Near-upright position to arm rise')]:
        title=titles[key]
        first,last=(role['events'][x] for x in (a,b))
        delta=interval_difference(last['time_interval_s'],first['time_interval_s'])
        if delta is None:
            observations.append(dict(question=key,status='unverified',interval_s=None,
                observation=title+': the supplied images do not resolve both events.'))
            continue
        lo,hi=delta
        held=[f for f in role['upright_ball_held_frames'] if first['frame_interval'][1]<=f<=last['frame_interval'][0]]
        held_span=(media['frame_timestamps_s'][str(held[-1])]-media['frame_timestamps_s'][str(held[0])]) if len(held)>=2 else 0.
        separated=lo>=minimum_resolved_separation_s and held_span>=minimum_resolved_separation_s
        status='visible_separation_candidate' if separated else 'no_resolved_upright_hold'
        text=f'{title}: the predicted event brackets imply a signed interval of {lo:+.2f} to {hi:+.2f} s.'
        text+=(' Upright samples with apparent ball-hand overlap also fall between these brackets; replay this interval before interpreting it.' if separated
               else ' These observations do not establish an extra upright hold or a technique fault.')
        if coarse:
            text+=' These are posture-state crossings, not verified catch, descent onset or arm-motion onset.'
        observations.append(dict(question=key,status=status,interval_s=delta,observation=text,
            evidence_frames=sorted(set(first['frame_interval']+last['frame_interval']+held)),
            upright_held_span_s=held_span,technical_fault=False))
    if coarse:
        held=role.get('apparent_upright_overlap_run')
        if held is not None and held['sample_span_s']>=minimum_resolved_separation_s:
            observations.append(dict(question='upright_overlap_sequence',status='replay_candidate',
                observation=f"Consecutive sampled frames show near-upright posture and apparent ball-hand overlap over {held['sample_span_s']:.2f} s. "
                  +'This is a sampled span, not proof of continuous control or an unnecessary pause. The catch may precede the visible window.',
                evidence_frames=held['frames'],sample_span_s=held['sample_span_s'],technical_fault=False))
    return dict(status='provisional_event_observations',observations=observations,action=None,
        reason='A temporal separation does not establish poor technique, intent, fatigue, or a need to move faster.',
        next_review='Confirm the event brackets in the source frames; identify whether any hold is deliberate rest before selecting a cue.',
        expert_quality_status='unverified')


def blank_annotation(case_id,source_group_id,media,role='target'):
    return dict(case_id=case_id,source_group_id=source_group_id,source_sha256=media['source_sha256'],role=role,
        rep_id=media['rep_id'] if role=='target' else media['reference_rep_id'],
        reviewer='',reviewer_qualification='',provenance='unlabeled',predictions_seen=None,
        events={e:dict(status='unlabeled',frame_interval=None) for e in EVENTS},
        issues=dict(post_receive_hold='unlabeled',rise_arm_pause='unlabeled'),notes='')


def evaluate_events(cases,predictions,annotations,*,roles=('target',)):
    """Official timing errors require attributed, prediction-blind HUMAN annotations.

    Assistant preannotations are retained as audit notes but never counted as human
    ground truth. Evaluation cannot select prompts, thresholds, or source splits.
    """
    if not roles or set(roles)-set(ROLES):raise ValueError('Invalid evaluation roles')
    byid={c['case_id']:c for c in cases}
    if len(byid)!=len(cases):raise ValueError('Duplicate evaluation case')
    pred={p['case_id']:p for p in predictions}
    if len(pred)!=len(predictions) or set(pred)-set(byid):raise ValueError('Unknown or duplicate prediction case')
    if any(p.get('case_fingerprint')!=case_fingerprint(byid[cid]) for cid,p in pred.items()):
        raise ValueError('Prediction belongs to a different frozen case/media')
    seen=set();rows=[];excluded=[]
    for ann in annotations:
        cid=ann.get('case_id');role=ann.get('role')
        if cid not in byid or role not in ROLES:raise ValueError('Annotation identity mismatch')
        case=byid[cid];media=case['media']
        expected=media['rep_id'] if role=='target' else media['reference_rep_id']
        if (ann.get('source_group_id')!=case['source_group_id'] or ann.get('source_sha256')!=media['source_sha256']
                or not _integer(ann.get('rep_id')) or ann['rep_id']!=expected):
            raise ValueError('Annotation source or rep mismatch')
        key=cid,role
        if key in seen:raise ValueError('Duplicate annotations: adjudicate raters first')
        seen.add(key)
        if not isinstance(ann.get('events'),dict) or set(ann['events'])!=set(EVENTS):raise ValueError('Invalid annotation events')
        if role not in roles:continue
        eligible=(ann.get('provenance')=='human_visual_annotation' and isinstance(ann.get('reviewer'),str) and bool(ann['reviewer'].strip())
                  and ann.get('predictions_seen') is False)
        if not eligible:
            excluded.append(dict(case_id=cid,role=role,reason='Requires attributed prediction-blind human review'))
        for event,truth in ann['events'].items():
            state=truth.get('status')
            if state not in ('unlabeled','uncertain','not_visible','observed'):raise ValueError('Invalid annotation status')
            interval=truth.get('frame_interval')
            if state!='observed':
                if interval is not None:raise ValueError('Unknown annotation must not invent a frame')
                continue
            window=media['windows'][role]
            if (not isinstance(interval,list) or len(interval)!=2 or not all(_integer(f) for f in interval)
                    or not window['start_frame']<=interval[0]<=interval[1]<window['end_frame']):
                raise ValueError('Annotation interval is out of bounds')
            if not eligible:continue
            # Every source frame is available to the human reviewer, not just model samples.
            ts=media['frame_timestamps_s']
            if any(str(f) not in ts for f in interval):raise ValueError('Missing source timestamp for annotation')
            truth_s=[ts[str(f)] for f in interval]
            checked=pred.get(cid,{}).get('checked',{})
            estimate=checked.get('roles',{}).get(role,{}).get('events',{}).get(event,{}) if checked.get('accepted') else {}
            guess=estimate.get('time_interval_s')
            row=dict(case_id=cid,role=role,event=event,source_group_id=case['source_group_id'],
                predicted=guess is not None,interval_distance_s=None,midpoint_error_s=None,prediction_width_s=None,
                human_interval_width_s=truth_s[1]-truth_s[0],
                prediction_estimand=estimate.get('estimand','event_interval_proposal'),
                estimate_is_posture_proxy=checked.get('estimator_kind')=='single_frame_posture_transitions')
            if guess is not None:
                row.update(interval_distance_s=max(0.,guess[0]-truth_s[1],truth_s[0]-guess[1]),
                    midpoint_error_s=abs(sum(guess)/2-sum(truth_s)/2),prediction_width_s=guess[1]-guess[0])
            rows.append(row)
    decided=[r for r in rows if r['predicted']]
    mean=lambda key:sum(r[key] for r in decided)/len(decided) if decided else None
    return dict(status='evaluated_event_timing' if rows else 'awaiting_independent_human_event_labels',
        n_human_events=len(rows),n_predictions=len(decided),coverage=len(decided)/len(rows) if rows else None,
        interval_distance_mae_s=mean('interval_distance_s'),midpoint_mae_s=mean('midpoint_error_s'),
        mean_prediction_width_s=mean('prediction_width_s'),rows=rows,excluded_annotations=excluded,
        evaluation_roles=list(roles),reference_reuse_not_counted_as_extra_target_samples=True,
        interpretation='Discrepancy of predictions/proxies from human event brackets; posture crossings may be systematically later than motion onset.',
        quality_accuracy=None,coaching_benefit=None)
