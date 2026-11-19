"""Optional semantic depth classifier. Torch is imported only when loading weights.

Yellow means acceptable-borderline depth, not uncertainty. This does not certify
the full Wall Ball repetition. Raw pose, segmentation and common schemas stay intact.
"""
from pathlib import Path
import numpy as np
from ..pose import file_hash

FEATURES = ('depth_p10', 'depth_median', 'depth_p90', 'stable_peak3', 'depth_mean', 'depth_std')
CLASSES = ('red', 'yellow', 'green')
DEFAULT_RED_YELLOW_MARGIN = .03
MEANINGS = {'red': 'insufficient_depth', 'yellow': 'acceptable_borderline_depth',
            'green': 'sufficient_depth_with_margin', 'Unverified': 'insufficient_evidence'}


def depth_features(proxies, frame, n_frames, fps):
    """Exact six-feature training contract; choose side by coverage/visibility.

    Context is +/-0.20 seconds around an existing bottom. It is intentionally not
    clipped to rep boundaries: changing this would change the trained features.
    """
    radius = round(.20 * fps)
    if frame-radius < 0 or frame+radius >= n_frames:
        return None, dict(reason='truncated_bottom_context')
    choices = []
    for side in ('left', 'right'):
        rows = [r for r in proxies if r['side'] == side and frame-radius <= r['frame_index'] <= frame+radius]
        values = np.array([r['depth_torso'] for r in rows], dtype=float)
        coverage = float(np.isfinite(values).mean()) if len(values) else 0.
        vis = np.array([min(r['hip_visibility'], r['knee_visibility'], r['shoulder_visibility']) for r in rows])
        visibility = float(vis[np.isfinite(vis)].mean()) if np.isfinite(vis).any() else 0.
        choices.append((coverage, visibility, side, values))
    coverage, visibility, side, values = max(choices, key=lambda v: (v[0], v[1]))
    triples = [float(np.median(values[i:i+3])) for i in range(len(values)-2) if np.isfinite(values[i:i+3]).all()]
    if coverage < .8 or not triples:
        return None, dict(reason='insufficient_depth_observations', side=side, coverage=coverage)
    finite = values[np.isfinite(values)]
    x = np.array([*np.quantile(finite, [.1, .5, .9]), max(triples), finite.mean(), finite.std()], dtype=np.float32)
    return x, dict(reason='usable', side=side, coverage=coverage, visibility=visibility)


def decision_color(scores, red_yellow_margin=DEFAULT_RED_YELLOW_MARGIN):
    """User-calibrated depth policy, not uncertainty or a calibrated probability.

    Expand yellow only into a narrow red/yellow boundary. Keep raw scores and
    argmax for auditing. Zero restores the original argmax decision exactly.
    """
    if not np.isfinite(red_yellow_margin) or not 0 <= red_yellow_margin <= 1:
        raise ValueError('Red/yellow score margin must be finite and in [0,1]')
    values = np.asarray([scores[c] for c in CLASSES], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1):
        raise ValueError('Three finite normalized class scores required')
    raw = CLASSES[int(values.argmax())]
    adjusted = (raw == 'red' and red_yellow_margin > 0 and scores['yellow'] > scores['green']
                and scores['red']-scores['yellow'] <= red_yellow_margin)
    return dict(raw_color=raw, color='yellow' if adjusted else raw, boundary_adjusted=bool(adjusted))


class DepthModel:
    def __init__(self, checkpoint, *, red_yellow_margin=DEFAULT_RED_YELLOW_MARGIN):
        decision_color(dict(red=1., yellow=0., green=0.), red_yellow_margin)
        self.red_yellow_margin = float(red_yellow_margin)
        import torch
        from torch import nn
        self.torch = torch
        self.path = Path(checkpoint)
        self.sha256 = file_hash(self.path)
        ck = torch.load(self.path, map_location='cpu', weights_only=True)
        if ck.get('classes') != list(CLASSES) or ck.get('label_semantics') != MEANINGS or ck.get('features') != list(FEATURES):
            raise ValueError('Semantic three-class checkpoint required; legacy binary yellow is incompatible')
        self.mean = np.asarray(ck['normalization']['mean'], dtype=np.float32)
        self.scale = np.asarray(ck['normalization']['scale'], dtype=np.float32)
        if self.mean.shape != (6,) or self.scale.shape != (6,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError('Invalid training normalization')
        self.model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Dropout(.1), nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 3))
        self.model.load_state_dict(ck['state_dict'])
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError('Nonfinite model weights')
        self.model.eval()
        self.seed = ck.get('seed')

    def predict(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (6,) or not np.isfinite(features).all():
            raise ValueError('Six finite depth features required')
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor((features-self.mean)/self.scale).reshape(1, -1)).numpy()[0].astype(float)
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite model output')
        exp = np.exp(logits-logits.max())
        scores = exp/exp.sum()
        order = np.sort(scores)
        scores = dict(zip(CLASSES, scores.tolist()))
        return dict(**decision_color(scores, self.red_yellow_margin), scores=scores,
                    margin=float(order[-1]-order[-2]))
