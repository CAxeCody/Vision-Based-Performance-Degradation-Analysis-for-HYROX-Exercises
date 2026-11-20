"""Conservative evidence framework, independent of candidate segmentation.

Image proxies never certify competition standards. Only explicit reviewed
evidence can pass/fail a rule; a positive pose proxy is not such evidence.
"""
from dataclasses import dataclass
import math
import numpy as np
from ..geometry import pixel_point, angle_deg

STATUSES = {'Valid', 'No Rep', 'Unverified'}
CHECKS = ('squat_depth', 'extension', 'target_contact', 'rule_context')
SIDES = {'left': (11, 13, 15, 23, 25, 27), 'right': (12, 14, 16, 24, 26, 28)}


@dataclass(frozen=True)
class Evidence:
    status: str = 'Unverified'
    reason: str = 'No verified rule evidence'
    frame: int | None = None
    source: str = 'pose_proxy'
    reviewer: str = ''

    def __post_init__(self):
        if self.status not in STATUSES or not self.reason.strip():
            raise ValueError('Invalid evidence status/reason')
        if self.frame is not None and (type(self.frame) is not int or self.frame < 0):
            raise ValueError('Invalid evidence frame')
        if self.status != 'Unverified' and (
                self.source != 'human_review' or not self.reviewer.strip() or self.frame is None):
            raise ValueError('Pass/fail requires attributed human review and an evidence frame')


def overall(checks):
    """A known failure dominates unknowns; every required check must pass."""
    if set(checks) != set(CHECKS) or any(not isinstance(v, Evidence) for v in checks.values()):
        raise ValueError('All required Evidence checks must be supplied')
    states = [checks[k].status for k in CHECKS]
    return 'No Rep' if 'No Rep' in states else ('Valid' if all(s == 'Valid' for s in states) else 'Unverified')


@dataclass(frozen=True)
class BallObservation:
    """Future pixel-space track; None coordinates mean missing, never zero-fill."""
    frame: int
    timestamp_s: float
    track_id: str
    center_px: tuple | None
    radius_px: float | None
    visible: bool
    tracking_confidence: float | None

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0 or not math.isfinite(self.timestamp_s) or self.timestamp_s < 0 or not self.track_id:
            raise ValueError('Invalid ball identity/time')
        if self.visible != (self.center_px is not None):
            raise ValueError('Visibility and coordinates disagree')
        if self.center_px is not None and (len(self.center_px) != 2 or not all(math.isfinite(v) for v in self.center_px)):
            raise ValueError('Invalid ball coordinates')
        if self.radius_px is not None and (not math.isfinite(self.radius_px) or self.radius_px <= 0):
            raise ValueError('Invalid radius')
        if self.tracking_confidence is not None and not 0 <= self.tracking_confidence <= 1:
            raise ValueError('Invalid tracking confidence')


@dataclass(frozen=True)
class TargetRegion:
    target_id: str
    polygon_px: tuple
    start_frame: int
    end_frame: int  # exclusive; time-dependent camera motion requires new region
    division_verified: bool = False

    def __post_init__(self):
        if not self.target_id or type(self.start_frame) is not int or type(self.end_frame) is not int or not 0 <= self.start_frame < self.end_frame:
            raise ValueError('Invalid target interval')
        if len(self.polygon_px) < 3 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in self.polygon_px):
            raise ValueError('Invalid target polygon')


@dataclass(frozen=True)
class PossibleContact:
    frame: int
    track_id: str
    target_id: str
    image_overlap: bool
    trajectory_change: bool = False

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0 or not self.track_id or not self.target_id:
            raise ValueError('Invalid possible-contact identity/frame')

    def evidence(self):
        # Even overlap + trajectory change alone is not proof of 3D contact.
        return Evidence(reason='Possible 2D contact only; depth/contact and correct target need review', frame=self.frame, source='ball_track_proxy')


def pose_proxies(pose, min_visibility=0.7):
    """Raw observed pixel coordinates only, no interpolated proof of validity."""
    if not 0 <= min_visibility <= 1:
        raise ValueError('Invalid visibility cutoff')
    w, h = pose.metadata['width'], pose.metadata['height']
    rows = []
    for f, landmarks in enumerate(pose.landmarks):
        for side, ids in SIDES.items():
            pts = [pixel_point(landmarks[j], w, h, min_visibility) if pose.detected[f] else None for j in ids]
            # Reject off-image landmarks as evidence, even with high model visibility.
            pts = [p if p is not None and 0 <= p[0] < w and 0 <= p[1] < h else None for p in pts]
            shoulder, elbow, wrist, hip, knee, ankle = pts
            torso = np.linalg.norm(np.subtract(shoulder, hip)) if shoulder and hip else math.nan
            depth = (hip[1] - knee[1]) / torso if hip and knee and torso > 1 else math.nan
            visibility = [float(landmarks[j, 3]) for j in ids]
            rows.append(dict(frame_index=f, timestamp_s=f/pose.metadata['fps'], side=side,
                             depth_torso=depth, depth_available=bool(np.isfinite(depth)),
                             knee_deg=angle_deg(hip, knee, ankle), hip_deg=angle_deg(shoulder, hip, knee),
                             elbow_deg=angle_deg(shoulder, elbow, wrist),
                             wrist_above_shoulder_torso=(shoulder[1]-wrist[1])/torso if shoulder and wrist and torso > 1 else math.nan,
                             shoulder_visibility=visibility[0], elbow_visibility=visibility[1], wrist_visibility=visibility[2],
                             hip_visibility=visibility[3], knee_visibility=visibility[4], ankle_visibility=visibility[5]))
    return rows


def assess(pose, analysis, *, view='unknown', reviews=None):
    """Return independent rep, check and frame tables. No shared schema changes.

    reviews maps (rep_id, check) to Evidence. Reviewers must inspect the full
    relevant phase before asserting an absence (No Rep), not only one frame.
    """
    if view not in {'unknown', 'poor', 'reviewed_side'}:
        raise ValueError('Unknown view assessment')
    proxies = pose_proxies(pose)
    by_frame = {(r['frame_index'], r['side']): r for r in proxies}
    supplements = next(t.rows for t in analysis.exercise_result.supplements if t.filename == 'wall_ball_repetitions.csv')
    extra = {r['rep_id']: r for r in supplements}
    reviews = reviews or {}
    legal = {(r['rep_id'], check) for r in analysis.repetitions for check in CHECKS}
    if set(reviews) - legal:
        raise ValueError('Review refers to unknown rep/check')
    rows, checks_out = [], []
    for rep in analysis.repetitions:
        rid, start, end = rep['rep_id'], rep['start_frame'], rep['end_frame']
        bottom = extra[rid]['bottom_frame']
        if not 0 <= start <= bottom < end <= len(pose.landmarks):
            raise ValueError('Invalid rep evidence interval')
        radius = max(1, round(.15*pose.metadata['fps']))
        sides = {}
        for side in SIDES:
            local = [by_frame[f, side] for f in range(max(start,bottom-radius), min(end,bottom+radius+1))]
            values = [r['depth_torso'] for r in local if r['depth_available']]
            sides[side] = (float(np.median(values)) if values else math.nan, len(values)/len(local))
        available = [v for v,c in sides.values() if c >= .8 and np.isfinite(v)]
        if not available:
            proxy = 'INSUFFICIENT_OBSERVATIONS'
        elif min(available) > .05:
            proxy = 'HIP_CENTER_BELOW_KNEE_2D'
        elif max(available) < -.05:
            proxy = 'HIP_CENTER_ABOVE_KNEE_2D'
        else:
            proxy = 'BORDERLINE_OR_SIDE_DISAGREEMENT'
        # Pose-only extension event is descriptive, not a rule threshold.
        candidates = [by_frame[f,s] for f in range(bottom+1,end) for s in SIDES
                      if np.isfinite(by_frame[f,s]['knee_deg']) and np.isfinite(by_frame[f,s]['hip_deg'])]
        best = max(candidates, key=lambda r:min(r['knee_deg'],r['hip_deg'])) if candidates else None
        extension_frame = best['frame_index'] if best else None
        checks = {
            'squat_depth': Evidence(reason=f'{proxy}; view={view}; image joint centers do not certify anatomical squat depth',frame=bottom),
            'extension': Evidence(reason='Observed extension is a pose event, not verified two-hand throw/full execution' if best else 'Missing reliable extension landmarks',frame=extension_frame),
            'target_contact': Evidence(reason='Ball/target/contact evidence unavailable'),
            'rule_context': Evidence(reason='Review applicable season/division, correct target/ball, start and two-hand execution; not certified by pose')}
        for check in CHECKS:
            if (rid,check) in reviews:
                ev = reviews[rid,check]
                if not isinstance(ev,Evidence) or ev.frame is not None and not start <= ev.frame < end:
                    raise ValueError('Review evidence must belong to its rep')
                checks[check] = ev
            ev = checks[check]
            checks_out.append(dict(rep_id=rid,check=check,status=ev.status,evidence_frame=ev.frame,
                                   evidence_timestamp=ev.frame/pose.metadata['fps'] if ev.frame is not None else None,
                                   source=ev.source,reviewer=ev.reviewer,reason=ev.reason))
        row = dict(rep_id=rid,video_id=analysis.video_id,run_id=analysis.run_id,start_frame=start,end_frame=end,
                   **{k+'_status':v.status for k,v in checks.items()},overall_validity=overall(checks),
                   confidence=None,reliability='HUMAN_REVIEW' if any(v.source=='human_review' for v in checks.values()) else 'POSE_PROXY_ONLY',
                   evidence_frame=bottom,evidence_timestamp=bottom/pose.metadata['fps'],view_assessment=view,depth_proxy=proxy,
                   left_depth_torso=sides['left'][0],right_depth_torso=sides['right'][0],
                   left_depth_coverage=sides['left'][1],right_depth_coverage=sides['right'][1],
                   extension_frame=extension_frame,extension_side=best['side'] if best else None,
                   extension_knee_deg=best['knee_deg'] if best else math.nan,
                   extension_hip_deg=best['hip_deg'] if best else math.nan,
                   extension_elbow_deg=best['elbow_deg'] if best else math.nan,
                   extension_wrist_height_torso=best['wrist_above_shoulder_torso'] if best else math.nan,
                   reason='; '.join(k+': '+v.reason for k,v in checks.items()))
        rows.append(row)
    return rows, checks_out, proxies
