"""Join depth, human reviews and ball evidence to unchanged Wall Ball reps.

Project validity checks depth + target criterion. Strict validity retains the
existing four human-reviewed checks. Neither overwrites common rep features.
"""
from dataclasses import dataclass
import math
from .wall_ball_validity import assess, Evidence, CHECKS
from .wall_ball_depth import depth_features
from .wall_ball_tracking import contact_evidence, box_distance

VERSION = 'wall_ball_assessment_v1.1'


def combine(states):
    return 'No Rep' if 'No Rep' in states else 'Valid' if all(s == 'Valid' for s in states) else 'Unverified'


def depth_status(color):
    if color not in {'green', 'yellow', 'red', 'Unverified'}:
        raise ValueError('Unknown depth color')
    return 'Valid' if color in {'green', 'yellow'} else 'No Rep' if color == 'red' else 'Unverified'


def validate_analysis(pose, analysis):
    if analysis.video_id != pose.metadata['source_sha256'][:16]:
        raise ValueError('Analysis/video identity mismatch')
    if analysis.pose_variant != 'raw':
        raise ValueError('Validity requires raw pose analysis')
    reps = analysis.repetitions
    extra = next(t.rows for t in analysis.exercise_result.supplements if t.filename == 'wall_ball_repetitions.csv')
    if len({r['rep_id'] for r in reps}) != len(reps) or len(extra) != len(reps) or {r['rep_id'] for r in extra} != {r['rep_id'] for r in reps}:
        raise ValueError('Rep/feature identity mismatch')
    bottoms = {r['rep_id']: r['bottom_frame'] for r in extra}
    previous_end = 0
    for rep in sorted(reps, key=lambda r: r['start_frame']):
        if any(type(rep[k]) is not int for k in ('rep_id', 'start_frame', 'end_frame')):
            raise ValueError('Integer rep identities/boundaries required')
        if not previous_end <= rep['start_frame'] <= bottoms[rep['rep_id']] < rep['end_frame'] <= len(pose.landmarks):
            raise ValueError('Invalid or overlapping half-open rep bounds')
        previous_end = rep['end_frame']
    return bottoms


def join_reviews(document, pose, analysis, bottoms):
    """Exact bottom-frame anchors, not candidate ordinals or positional CSV joins.

    Unmatched/excluded candidates are retained in the audit, never assigned to a
    neighboring rep. Evidence frames must remain inside [start,end).
    """
    if document is None:
        return {}, []
    if document.get('video_sha256') != pose.metadata['source_sha256'] or document.get('version') != 1:
        raise ValueError('Review version/video hash mismatch')
    if document.get('run_id') not in (None, analysis.run_id):
        raise ValueError('Review run identity mismatch')
    if not isinstance(document.get('reviews'), list):
        raise ValueError('Review list required')
    by_bottom = {bottoms[r['rep_id']]: r for r in analysis.repetitions}
    joined, audit, ids = {}, [], set()
    for item in document['reviews']:
        eid = item.get('evidence_id')
        if not isinstance(eid, str) or not eid.strip() or eid in ids:
            raise ValueError('Unique nonempty evidence_id required')
        ids.add(eid)
        check = item.get('check')
        if check not in CHECKS or not isinstance(item.get('reviewer'), str) or not item['reviewer'].strip() or not isinstance(item.get('reason'), str) or not item['reason'].strip():
            raise ValueError('Check, reviewer and reason required')
        bottom, frame = item.get('bottom_frame'), item.get('evidence_frame')
        if type(bottom) is not int or type(frame) is not int or not 0 <= bottom < len(pose.landmarks) or not 0 <= frame < len(pose.landmarks):
            raise ValueError('Valid integer bottom/evidence frames required')
        label = item.get('label')
        legal = {'green', 'yellow', 'red', 'Unverified'} if check == 'squat_depth' else {'criterion_met', 'criterion_failed', 'confirmed_contact', 'possible_contact', 'no_visible_contact', 'Unverified'} if check == 'target_contact' else {'Valid', 'No Rep', 'Unverified'}
        if label not in legal:
            raise ValueError('Invalid human label for check')
        if check == 'target_contact' and label in {'criterion_met', 'criterion_failed', 'confirmed_contact'} and item.get('correct_target_verified') is not True:
            raise ValueError('Decisive target reviews require correct_target_verified=true')
        rep = by_bottom.get(bottom)
        audit_row = dict(evidence_id=eid, check=check, bottom_frame=bottom, evidence_frame=frame, label=label,
                         reviewer=item['reviewer'], reason=item['reason'], matched_rep_id=None, join_status='UNMATCHED_BOTTOM')
        if rep is not None:
            rid = rep['rep_id']
            if item.get('rep_id', rid) != rid or not rep['start_frame'] <= frame < rep['end_frame']:
                raise ValueError('Review rep or half-open evidence boundary mismatch')
            if (rid, check) in joined:
                raise ValueError('Duplicate review for rep/check; supply a single resolved revision')
            joined[rid, check] = dict(item)
            audit_row.update(matched_rep_id=rid, join_status='MATCHED')
        audit.append(audit_row)
    return joined, audit


def align_ball_rows(rows, pose, analysis):
    """Ignore old rep IDs; validate timebase and map observations to current reps."""
    if rows is None:
        return None
    result, seen = [], set()
    for original in rows:
        row = dict(original)
        f = row.get('frame_index')
        if type(f) is not int or f in seen or not 0 <= f < len(pose.landmarks):
            raise ValueError('Invalid or duplicate ball frame')
        seen.add(f)
        t = row.get('timestamp_s')
        if not isinstance(t, (int, float)) or not math.isfinite(t) or abs(t-f/pose.metadata['fps']) > 1e-5:
            raise ValueError('Ball timebase mismatch')
        if type(row.get('missing_detection')) is not bool:
            raise ValueError('Explicit missing detection boolean required')
        if row['missing_detection'] and any(row.get(k) is not None for k in ('center_x','center_y','bbox_x','bbox_y','bbox_w','bbox_h')):
            raise ValueError('Missing ball observations must not contain predicted/stale coordinates')
        if not row['missing_detection']:
            keys = ('center_x', 'center_y', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'tracking_confidence')
            if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k]) for k in keys):
                raise ValueError('Invalid observed ball geometry/score')
            if min(row['bbox_x'], row['bbox_y']) < 0 or min(row['bbox_w'], row['bbox_h']) <= 0 or row['bbox_x']+row['bbox_w'] > pose.metadata['width'] or row['bbox_y']+row['bbox_h'] > pose.metadata['height'] or not 0 <= row['tracking_confidence'] <= 1:
                raise ValueError('Ball box/score out of range')
            if not row['bbox_x'] <= row['center_x'] <= row['bbox_x']+row['bbox_w'] or not row['bbox_y'] <= row['center_y'] <= row['bbox_y']+row['bbox_h']:
                raise ValueError('Ball center outside observation box')
        row['rep_id'] = next((r['rep_id'] for r in analysis.repetitions if r['start_frame'] <= f < r['end_frame']), None)
        result.append(row)
    return sorted(result, key=lambda r: r['frame_index'])


def height_return_evidence(rows, rep, bottom, target, fps):
    """Project-only high/return proxy, NEVER confirmation of physical contact.

    Require a reviewed visible target, sufficient height near ROI, and uninterrupted
    observations with two UP and two DOWN directions in one track segment.
    A failed proxy is unknown, never proof of a miss. Gravity can cause reversal.
    """
    if target.get('status') != 'VISIBLE_REGION' or target.get('correct_target_verified') is not True:
        return dict(status='Unverified', frame=None, reason='Visible correct target not reviewed')
    tx, ty, tw, th = target['bbox']
    phase = [r for r in rows if bottom < r['frame_index'] < rep['end_frame']]
    radius = max(2, round(.5*fps))
    for candidate in phase:
        if candidate['missing_detection'] or box_distance(tuple(candidate['bbox_'+k] for k in ('x', 'y', 'w', 'h')), target['bbox']) > 15 or candidate['center_y'] > ty+th:
            continue
        f = candidate['frame_index']
        window = [r for r in phase if f-radius <= r['frame_index'] <= f+radius]
        # CSRT success flags are not template correlation scores. A future detector
        # needs its own reviewed score contract before enabling automatic passes.
        if len(window) < 5 or any(r['missing_detection'] or r.get('source') != 'image_template_match' or r['tracking_confidence'] < .6 for r in window):
            continue
        frames = [r['frame_index'] for r in window]
        if frames != list(range(frames[0], frames[-1]+1)) or len({r.get('track_segment') for r in window}) != 1 or window[0].get('track_segment') is None:
            continue
        # Derive reversal from observations rather than trusting a cached label.
        moves = [(b['frame_index'], b['center_y']-a['center_y']) for a,b in zip(window,window[1:])]
        if sum(dy < -2 and frame <= f for frame,dy in moves) >= 2 and sum(dy > 2 and frame > f for frame,dy in moves) >= 2:
            return dict(status='Valid', frame=f, reason='Project height-and-return criterion only; gravity/2D trajectory cannot confirm target impact')
    return dict(status='Unverified', frame=None, reason='No uninterrupted high-and-return evidence; not proof of Miss')


@dataclass
class Assessment:
    rows: list
    checks: list
    reviews: list
    ball_rows: list
    contact_rows: list
    contact_events: list


def assess_integrated(pose, analysis, *, model=None, review_document=None, ball_rows=None,
                      target=None, view_reviewed=False, policy='project', ball_policy='height_and_return'):
    if policy not in {'project', 'strict'} or ball_policy not in {'height_and_return', 'review_only'}:
        raise ValueError('Unknown validity policy')
    bottoms = validate_analysis(pose, analysis)
    human, review_audit = join_reviews(review_document, pose, analysis, bottoms)
    aligned = align_ball_rows(ball_rows, pose, analysis)
    if aligned is not None and target is None:
        raise ValueError('Ball rows require target state (including TARGET_NOT_VISIBLE)')
    if target is not None:
        if target.get('status') not in {'TARGET_NOT_VISIBLE', 'CANDIDATE_REGION', 'VISIBLE_REGION'}:
            raise ValueError('Invalid target status')
        if target['status'] == 'TARGET_NOT_VISIBLE':
            if target.get('bbox') is not None:raise ValueError('Invisible target cannot have invented ROI')
        else:
            box = target.get('bbox')
            if not isinstance(box, (tuple, list)) or len(box) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):raise ValueError('Invalid target ROI')
            x,y,w,h=box
            if min(x,y)<0 or min(w,h)<=0 or x+w>pose.metadata['width'] or y+h>pose.metadata['height']:raise ValueError('Target ROI out of image')
    strict_reviews = {}
    for key, item in human.items():
        label = item['label']
        status = depth_status(label) if key[1] == 'squat_depth' else ('Valid' if label == 'confirmed_contact' else 'No Rep' if label == 'criterion_failed' else 'Unverified') if key[1] == 'target_contact' else label
        strict_reviews[key] = Evidence(status, item['reason'], item['evidence_frame'], 'human_review', item['reviewer'])
    legacy_rows, _, proxies = assess(pose, analysis, view='reviewed_side' if view_reviewed else 'unknown', reviews=strict_reviews)
    legacy = {r['rep_id']: r for r in legacy_rows}
    contacts, contact_events = [], []
    if aligned is not None:
        contact_reps = [dict(r, contact_start_frame=bottoms[r['rep_id']]+1) for r in analysis.repetitions]
        contacts, contact_events, _ = contact_evidence(aligned, contact_reps, target)
        # Imported sparse tracks must not inflate coverage by omitting missing rows.
        for contact, rep in zip(contacts, analysis.repetitions):
            length = rep['end_frame']-rep['start_frame']
            if contact['frames'] < length and contact['contact_evidence'] == 'No Visible Contact':
                contact.update(contact_evidence='Unverified',reason='Sparse/incomplete trajectory; not proof of Miss')
            contact.update(frames=length,candidate_coverage=contact['detected_frames']/length)
    contact_lookup = {r['rep_id']: r for r in contacts}
    output, checks = [], []
    for rep in analysis.repetitions:
        rid = rep['rep_id'];bottom = bottoms[rid]
        x, quality = depth_features(proxies, bottom, len(pose.landmarks), pose.metadata['fps'])
        prediction = dict(color='Unverified', scores=None, margin=None)
        if model is not None and x is not None and view_reviewed:
            prediction = model.predict(x)
        color = prediction['color'];depth_source = 'mlp' if color != 'Unverified' else 'unavailable'
        depth_frame = bottom if color != 'Unverified' else None
        reason = 'Experimental semantic MLP; class scores are not calibrated confidence' if depth_source == 'mlp' else 'No model, usable pose context, or reviewed view/identity'
        if prediction.get('boundary_adjusted'):
            reason += '; user-calibrated red/yellow boundary expansion, margin='+str(model.red_yellow_margin)
        correction = human.get((rid, 'squat_depth'))
        if correction:
            color = correction['label'];depth_source = 'human_review';depth_frame = correction['evidence_frame'];reason = correction['reason']
        depth = depth_status(color)
        ball = dict(status='Unverified', frame=None, reason='No target evidence')
        ball_source = 'unavailable'
        if aligned is not None and ball_policy == 'height_and_return' and view_reviewed:
            ball = height_return_evidence(aligned, rep, bottom, target, pose.metadata['fps']);ball_source = 'ball_height_return_proxy'
        target_review = human.get((rid, 'target_contact'))
        contact_status = contact_lookup.get(rid, {}).get('contact_evidence', 'Unverified')
        confirmed = False
        if target_review:
            label = target_review['label']
            ball = dict(status='Valid' if label in {'criterion_met', 'confirmed_contact'} else 'No Rep' if label == 'criterion_failed' else 'Unverified', frame=target_review['evidence_frame'], reason=target_review['reason'])
            ball_source = 'human_review';confirmed = label == 'confirmed_contact'
            contact_status = {'confirmed_contact':'Confirmed Contact', 'possible_contact':'Possible Contact', 'no_visible_contact':'No Visible Contact'}.get(label, 'Unverified')
        project = combine([depth, ball['status']])
        strict = legacy[rid]['overall_validity']
        identity = dict(video_id=analysis.video_id, run_id=analysis.run_id, rep_id=rid)
        row = dict(**identity, start_frame=rep['start_frame'], end_frame=rep['end_frame'], bottom_frame=bottom,
                   depth_model_color=prediction['color'], depth_color=color, depth_acceptable=True if color in {'green','yellow'} else False if color=='red' else None,
                   depth_model_raw_color=prediction.get('raw_color',prediction['color']),
                   depth_boundary_adjusted=prediction.get('boundary_adjusted',False),
                   depth_red_yellow_margin=getattr(model,'red_yellow_margin',None),
                   depth_source=depth_source, depth_model_sha256=getattr(model, 'sha256', None),
                   depth_score_red=prediction['scores']['red'] if prediction['scores'] else None,
                   depth_score_yellow=prediction['scores']['yellow'] if prediction['scores'] else None,
                   depth_score_green=prediction['scores']['green'] if prediction['scores'] else None,
                   depth_score_margin=prediction['margin'], depth_feature_side=quality.get('side'),
                   depth_feature_coverage=quality.get('coverage'), squat_depth_status=depth,
                   extension_status=legacy[rid]['extension_status'], rule_context_status=legacy[rid]['rule_context_status'],
                   target_contact_status=legacy[rid]['target_contact_status'], target_criterion_status=ball['status'],
                   target_evidence_source=ball_source, contact_evidence=contact_status, confirmed_contact=confirmed,
                   project_validity=project, strict_overall_validity=strict,
                   overall_validity=project if policy=='project' else strict, validity_policy=policy,
                   confidence=None, reliability='EXPERIMENTAL_MODEL_OR_PROXY' if depth_source=='mlp' or ball_source=='ball_height_return_proxy' else 'HUMAN_REVIEW_OR_MISSING',
                   evidence_frame=bottom, evidence_timestamp=bottom/pose.metadata['fps'],
                   depth_evidence_frame=depth_frame, target_evidence_frame=ball['frame'],
                   reason='depth: '+reason+'; target: '+ball['reason'])
        output.append(row)
        for check, state, frame, source, why in [('squat_depth', depth, depth_frame, depth_source, reason), ('target_criterion', ball['status'], ball['frame'], ball_source, ball['reason'])]:
            item = correction if check=='squat_depth' else target_review
            checks.append(dict(**identity, check=check, scope='project', status=state, evidence_frame=frame,
                               evidence_timestamp=frame/pose.metadata['fps'] if frame is not None else None,
                               source=source, reviewer=item['reviewer'] if item else '', evidence_id=item['evidence_id'] if item else '', reason=why))
        for check in CHECKS:
            item = human.get((rid,check));ev = strict_reviews.get((rid,check))
            checks.append(dict(**identity, check=check, scope='strict', status=legacy[rid][check+'_status'],
                               evidence_frame=ev.frame if ev else None, evidence_timestamp=ev.frame/pose.metadata['fps'] if ev and ev.frame is not None else None,
                               source='human_review' if ev else 'unavailable', reviewer=ev.reviewer if ev else '',
                               evidence_id=item['evidence_id'] if item else '', reason=ev.reason if ev else 'Strict rule evidence unavailable'))
    return Assessment(output, checks, review_audit, aligned or [], contacts, contact_events)
