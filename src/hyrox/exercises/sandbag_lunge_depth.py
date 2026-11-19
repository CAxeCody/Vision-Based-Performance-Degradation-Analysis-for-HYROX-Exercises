"""Observed bottom-context features for experimental lunge depth classification.

The lower projected knee-to-ankle gap is a rear-knee proxy, not ground contact.
Both sides must be observable to select a side. No imputed coordinates are used.
"""
import math
import numpy as np
from ..geometry import pixel_point
from .sandbag_lunge import in_image

FEATURE_VERSION = 'lunge_projected_knee_gap_v1'
FEATURES = ('gap_p10', 'gap_median', 'gap_p90', 'stable_min3', 'gap_mean', 'gap_std')
CLASSES = ('red', 'yellow', 'green')
BINARY_CLASSES = ('yellow', 'green')
RED_LABEL_RULE = 'Human observes rear knee clearly not touching ground at the true lunge bottom; not an intermediate descent frame'
MEANINGS = dict(red='insufficient_lunge_depth', yellow='acceptable_borderline_lunge_depth',
                green='sufficient_lunge_depth_with_margin', Unverified='insufficient_evidence')
CONTEXT_S = .20
MIN_COVERAGE = .8


def frame_proxies(pose, min_visibility=.5):
    if not math.isfinite(min_visibility) or not 0 <= min_visibility <= 1:
        raise ValueError('Visibility must be in [0,1]')
    rows = []
    width, height = pose.metadata['width'], pose.metadata['height']
    for i, lm in enumerate(pose.landmarks):
        for side, offset in (('left',0),('right',1)):
            ids = (11+offset,23+offset,25+offset,27+offset)
            gap, visibility = math.nan, math.nan
            if pose.detected[i] and in_image(lm, ids, min_visibility):
                shoulder, hip, knee, ankle = [pixel_point(lm[j],width,height,min_visibility) for j in ids]
                torso = np.linalg.norm(np.asarray(shoulder)-hip)
                if torso > 1e-8:
                    gap = float((ankle[1]-knee[1])/torso)
                    visibility = float(min(lm[j,3] for j in ids))
            rows.append(dict(frame_index=i,timestamp_s=i/pose.metadata['fps'],side=side,
                             knee_ankle_gap_torso=gap,visibility=visibility))
    return rows


def depth_features(proxies, frame, n_frames, fps):
    if type(frame) is not int or not 0 <= frame < n_frames or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Valid bottom frame and FPS required')
    radius = max(1, round(CONTEXT_S*fps))
    quality = dict(reason='truncated_bottom_context', side=None, coverage=0., visibility=None)
    if frame-radius < 0 or frame+radius >= n_frames:
        return None, quality
    choices = []
    for side in ('left','right'):
        window = [r for r in proxies if r['side']==side and frame-radius <= r['frame_index'] <= frame+radius]
        if [r['frame_index'] for r in window] != list(range(frame-radius,frame+radius+1)):
            raise ValueError('Proxy table must have consecutive unique bilateral frames')
        values = np.asarray([r['knee_ankle_gap_torso'] for r in window],float)
        good = np.isfinite(values)
        coverage = float(good.mean())
        triples = [float(np.median(values[i:i+3])) for i in range(len(values)-2)
                   if np.isfinite(values[i:i+3]).all()]
        if coverage < MIN_COVERAGE or not triples:
            return None, dict(reason='insufficient_bilateral_depth_observations',side=side,
                              coverage=coverage,visibility=None)
        finite = values[good]
        vis = np.asarray([r['visibility'] for r in window],float)
        visibility = float(vis[np.isfinite(vis)].mean()) if np.isfinite(vis).any() else None
        choices.append((float(np.median(finite)),side,finite,triples,coverage,visibility))
    _, side, finite, triples, coverage, visibility = min(choices,key=lambda r:r[0])
    x = np.asarray([*np.quantile(finite,[.1,.5,.9]),min(triples),finite.mean(),finite.std()],float)
    return x, dict(reason='usable',side=side,coverage=coverage,visibility=visibility)
