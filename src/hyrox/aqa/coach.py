"""Evidence-led coaching cards. Measurements are authored by code, never an LLM.

These are reviewable practice suggestions, not validated quality/fatigue scores.
The first repetitions are descriptive references, not demonstrations of ideal form.
"""
from collections import defaultdict
import re

VERSION = 'wall_ball_coach_v1.1'
SOURCE = 'https://www.crossfit.com/essentials/the-wall-ball'

PATTERNS = {
    'normal_return_wait': ('Return wait is visible', None,
        'Allow time for the returning ball. These images do not justify rushing the squat.'),
    'extra_reset_after_catch': ('Possible reset after receiving the ball',
        'On a comfortable set, keep the ball close as you receive it and let your knees and hips bend into the next squat, avoiding a separate stand-and-reset when the catch allows it.',
        'Compare the receive-to-descent transition in a new recording; keep the same depth and control. Do not aim to remove normal ball flight time.'),
    'separate_rise_and_arm_motion': ('Possible pause between the rise and arm motion',
        'Practise a smooth leg-and-hip drive that flows into the arm motion, rather than a separate stop followed by an arm-only push. Use a comfortable load.',
        'Check whether the visible transition becomes smoother without losing depth or target consistency. No ideal millisecond lag is prescribed.'),
    'visible_trunk_change': ('Possible change in trunk control during the rise',
        'Keep the ball close and aim for a steady torso through the rise. Compare a few comfortable repetitions before trying to move faster.',
        'Replay the same rise interval from the same camera. This does not diagnose spinal rounding or require a perfectly vertical torso.'),
    'depth_or_range_change': ('Visible change in movement range',
        'Prioritize a repeatable, controlled squat over matching the fastest repetition. Use the separate depth check to review the bottom position.',
        'Check the next set from the same view. A projected angle range does not establish competition validity.'),
    'boundary_or_clip_effect': ('Boundary or incomplete-cycle effect', None,
        'Do not change technique based on this duration difference. Review the start/end alignment or use a complete cycle.'),
    'no_clear_difference': ('No clear technique issue in the supplied images', None,
        'No corrective cue is justified from this comparison. Consistency alone does not prove good technique.'),
    'cannot_tell': ('Insufficient visual evidence', None,
        'Review the continuous clip; sparse frames or occlusion may hide the transition.'),
    'detection_error': ('Detection error', None,
        'Exclude this pose interval from technique interpretation. No athlete correction is inferred.'),
}


def plans(assessment, limit=3):
    """Select largest supported changes, plus a control; fixed before model output.

    Selection ranks measurement departures, never presumed bad technique. Reports
    retain all reps, including those not selected for the optional visual model.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('Positive visual review limit required')
    records = {r['rep_id']: r for r in assessment['records']}
    grouped = defaultdict(list)
    for cue in assessment['review_cues']:
        grouped[cue['rep_id']].append(cue)
    ranked = []
    for rid, cues in grouped.items():
        # Fixed preference for phase decomposition over overlapping aggregate flags.
        chosen = min(cues, key=lambda c: (
            0 if c.get('largest_changed_interval') else 1,
            0 if c['metric'] == 'start_to_bottom_s' else 1,
            c['metric']))
        score = max((abs(f['value']-f['reference_median']) / max(f['tolerance'], 1e-9)
                     for f in assessment['findings'] if f['rep_id'] == rid and f['status'] == 'review'), default=0.)
        ranked.append((score, rid, chosen))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    picks, seen_categories = [], set()
    for _, rid, cue in ranked:
        category = cue.get('largest_changed_interval') or cue['dimension']
        if category not in seen_categories and len(picks) < limit:
            picks.append((rid, cue)); seen_categories.add(category)
    if len(picks) < limit:
        remaining = [r['rep_id'] for r in records.values() if r['eligible'] and r['rep_id'] not in dict(picks)]
        for i in sorted({0, len(remaining)//2, len(remaining)-1}):
            if remaining and len(picks) < limit:
                picks.append((remaining[i], None))
    result = []
    for rid, cue in picks:
        rep = records[rid]
        refs = next(g['reference_rep_ids'] for g in assessment['comparison_groups'] if rid in g['rep_ids'])
        reference = cue.get('comparison_rep_id') if cue else None
        if reference is None:
            reference = next((r for r in refs if r != rid), None)
        if reference is None:
            continue
        ref = records[reference]
        allowed = ['no_clear_difference', 'cannot_tell', 'detection_error', 'boundary_or_clip_effect']
        metrics = ['duration_s', 'start_to_bottom_s', 'pre_flexion_s', 'flexion_to_bottom_s',
                   'bottom_to_extension_s', 'post_extension_s']
        category = 'control_comparison'
        if cue:
            category = cue.get('largest_changed_interval') or cue['metric']
            if cue['dimension'] == 'rhythm':
                allowed += ['normal_return_wait', 'extra_reset_after_catch']
            elif cue['dimension'] == 'coordination':
                allowed += ['separate_rise_and_arm_motion']
            elif cue['dimension'] == 'trunk_control':
                allowed += ['visible_trunk_change']
            elif cue['dimension'] == 'motion_range':
                allowed += ['depth_or_range_change']
            metrics.append(cue['metric'])
        facts = []
        for key in dict.fromkeys(metrics):
            a, b = rep['metrics'][key], ref['metrics'][key]
            if not (a['stable'] and b['stable'] and a['value'] is not None and b['value'] is not None):
                continue
            definition = next(d for d in assessment['definitions'] if d['key'] == key)
            facts.append(dict(id=f'R{rid}:{key}', metric=key, target=a['value'], reference=b['value'],
                              difference=a['value']-b['value'], unit=definition['unit'],
                              definition=definition['definition']))
        observation = describe(category, facts, rid, reference)
        result.append(dict(rep_id=rid, reference_rep_id=reference, category=category,
                           target_start_frame=rep['start_frame'], target_end_frame=rep['end_frame'],
                           reference_start_frame=ref['start_frame'], reference_end_frame=ref['end_frame'],
                           fps=assessment['fps'], facts=facts, observation=observation,
                           allowed_patterns=allowed, candidate_only=True))
    return result


def describe(category, facts, rid, reference):
    indexed = {f['metric']: f for f in facts}
    prefix = f'Rep {rid} compared with Rep {reference}: '
    if category == 'pre_flexion_s' and all(k in indexed for k in ('pre_flexion_s','flexion_to_bottom_s')):
        a,b = indexed['pre_flexion_s'], indexed['flexion_to_bottom_s']
        return (prefix + f"the interval before sustained knee flexion changed by {a['difference']:+.2f} s "
                f"({a['reference']:.2f} to {a['target']:.2f} s); the flexion-to-bottom interval changed by "
                f"{b['difference']:+.2f} s. This does not establish a slower squat or a delayed catch.")
    if category == 'post_extension_s' and 'post_extension_s' in indexed:
        f=indexed['post_extension_s']
        return prefix + (f"the extension-to-segment-end interval changed by {f['difference']:+.2f} s. "
                         'This includes boundary effects; it is not measured ball-flight time or proof of faster movement.')
    if category in indexed:
        f=indexed[category]
        return prefix + f"{category} changed from {f['reference']:.3f} to {f['target']:.3f} {f['unit']}. This is a review candidate, not a technique diagnosis."
    return prefix + 'a control comparison without a supported departure in the selected measurements. No correction is presumed necessary.'


def depth_feedback(validity, assessment, detection_errors=()):
    """A resolved red depth finding can ground a cue; yellow is acceptable.

    This consumes separate validity evidence. It does not recalculate a label or
    turn depth into an overall AQA score. Classifier-only findings need replay.
    """
    records={r['rep_id']:r for r in assessment['records']}
    cards=[]
    for v in validity:
        rid=int(v['rep_id'])
        if rid not in records:raise ValueError('Validity/AQA Rep mismatch')
        r=records[rid]
        if v['video_id']!=assessment['video_id'] or v['run_id']!=assessment['run_id']:
            raise ValueError('Validity/AQA identity mismatch')
        if any(int(v[k])!=r[k] for k in ('start_frame','end_frame','bottom_frame')):
            raise ValueError('Validity/AQA boundary mismatch')
        if rid in detection_errors or not r['eligible'] or v['depth_color']!='red':continue
        reviewed=v['depth_source']=='human_review'
        cards.append(dict(rep_id=rid,frame=int(v['depth_evidence_frame']),
            timestamp_s=int(v['depth_evidence_frame'])/assessment['fps'],source=v['depth_source'],
            status='reviewed_depth_issue' if reviewed else 'classifier_candidate_needs_replay',
            observation=('Your supplied review marks this squat as too shallow.' if reviewed else
                         'The depth MLP flags this squat as shallow; verify the bottom image before changing technique.'),
            action='For a few controlled repetitions, prioritize reaching a repeatable squat bottom before driving upward. Use a comfortable load rather than trying to match your quickest cycle.',
            next_check='Record from the same side view and review the bottom position. Yellow remains acceptable-borderline, not a failed depth check; ball/target validity is separate.',
            source_url=SOURCE))
    return cards


def screen(plan, response, media):
    """Mechanical grounding checks, not a claim that the model sees correctly."""
    required = {'rep_id','pattern','target_frames','reference_frames','rationale'}
    errors = []
    if not isinstance(response, dict) or set(response) != required:
        return dict(accepted=False, errors=['Invalid response fields'])
    if type(response['rep_id']) is not int or response['rep_id'] != plan['rep_id']:
        errors.append('Wrong rep identity')
    pattern = response['pattern']
    if pattern not in plan['allowed_patterns']:
        errors.append('Pattern unsupported by measured candidate')
    for role in ('target','reference'):
        frames=response[f'{role}_frames']
        actual=media[f'{role}_frames']
        if (not isinstance(frames,list) or any(type(f) is not int for f in frames)
                or len(set(frames)) != len(frames) or any(f not in actual for f in frames)):
            errors.append(f'Invalid {role} frame citations')
        elif pattern not in ('cannot_tell','detection_error') and len(frames)<2:
            errors.append(f'Two {role} frames required for a sequence claim')
    if not isinstance(response['rationale'],str) or len(response['rationale']) > 1200:
        errors.append('Invalid rationale')
    else:
        # A previously observed failure read source frame 824 as "824 seconds".
        # The visual selector has no job that requires numerical claims.
        rationale=response['rationale']
        if re.search(r'\d+(?:\.\d+)?\s*(?:seconds?|secs?|s\b|milliseconds?|ms\b|degrees?|deg\b|°|%)', rationale, re.I):
            errors.append('Visual rationale contains an unauthorized quantitative claim')
        timing_changed=any(f['unit']=='s' and abs(f['difference']) > 1/plan['fps']+1e-9 for f in plan['facts'])
        if timing_changed and re.search(r'\bidentical\b.*\btiming\b|\bsame timing\b',rationale,re.I):
            errors.append('Identical-timing claim contradicts supplied measurements')
    if errors:
        return dict(accepted=False, errors=errors)
    title, cue, next_check = PATTERNS[pattern]
    return dict(accepted=True, errors=[], pattern=pattern, title=title,
                status='detection_error' if pattern=='detection_error' else 'provisional_visual_interpretation',
                action=cue, next_check=next_check, source_url=SOURCE,
                target_frames=response['target_frames'], reference_frames=response['reference_frames'],
                advice_source='Reviewed cue library selected by local model; conditional, not expert-validated',
                raw_prose_displayed=False)
