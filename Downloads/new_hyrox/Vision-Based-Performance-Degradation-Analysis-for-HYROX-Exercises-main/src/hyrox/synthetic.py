"""Synthetic side-view skeletons with known ground truth, for development experiments and tests.

These clips have exact step/stroke peak frames, which real video does not. Results on them show
how the algorithms behave under controlled noise, dropout, zoom and slowdown. They are NOT
accuracy on real athletes: there is no sled, clothing, occlusion, camera shake or real turn.
"""
from pathlib import Path
import numpy as np
from .pose import PoseData

W, H, FPS = 640, 360, 30.


def phase(seconds, leg_hz_start, leg_hz_end=None, turn_period_s=None, dip_s=1.0, dip_factor=.5,
          turn_offset_s=0.):
    """Accumulated limb phase. Steps/exchanges per second = 2 x leg_hz.

    leg_hz_end gives a smooth slowdown. turn_period_s adds a cadence dip of dip_s seconds
    centered on each turn (mechanical stand-in for a turnaround, not a model of one).
    """
    t = np.arange(int(seconds * FPS)) / FPS
    end = leg_hz_start if leg_hz_end is None else leg_hz_end
    freq = np.linspace(leg_hz_start, end, len(t))
    if turn_period_s:
        distance = np.abs(((t + turn_offset_s + turn_period_s / 2) % turn_period_s) - turn_period_s / 2)
        freq = np.where(distance < dip_s / 2, freq * dip_factor, freq)
    return np.cumsum(freq) / FPS * 2 * np.pi


def truth_peak_frames(phi):
    """Frames where |sin(phi)| peaks; the first/last frame can never be a detectable peak."""
    targets = np.pi / 2 + np.pi * np.arange(int((phi[-1] - np.pi / 2) // np.pi) + 1)
    right = np.clip(np.searchsorted(phi, targets), 1, len(phi) - 1)
    left = right - 1
    nearest = np.where(np.abs(phi[left] - targets) <= np.abs(phi[right] - targets), left, right)
    return [int(i) for i in nearest if 0 < i < len(phi) - 1]


def build_pose(kind, phi, speed_px_s=0., mirror=False, drop=(), turn_period_s=None,
               zoom=1., jitter_px=0., rng=None, amplitude_px=None, turn_offset_s=0.):
    """kind 'push': ankles alternate; 'pull': wrists alternate.

    amplitude_px may be an array (per frame) to model stride shrinking. turn_period_s flips
    hip travel direction on a fixed schedule. zoom scales the image about the athlete.
    """
    n = len(phi)
    lm = np.full((n, 33, 4), np.nan)
    detected = np.ones(n, dtype=bool)
    drop = set(drop)
    amp = np.full(n, 40.) if amplitude_px is None else np.asarray(amplitude_px, dtype=float)
    t = np.arange(n) / FPS
    sign = np.ones(n) if not turn_period_s else np.where(((t + turn_offset_s) // turn_period_s) % 2 == 0, 1., -1.)
    hip_x = 70. + np.cumsum(speed_px_s * sign) / FPS
    for i in range(n):
        if i in drop:
            detected[i] = False
            continue
        hx, hy = hip_x[i], 200.
        sx, sy = hx + 50, hy - 87            # torso length 100 px, 30 degrees from vertical
        wave = np.sin(phi[i])
        pts = {23: (hx, hy), 24: (hx, hy), 11: (sx, sy), 12: (sx, sy)}
        if kind == "push":
            ax = {27: hx + amp[i] * wave, 28: hx - amp[i] * wave}
            wrists = {15: (sx + 70, sy + 20), 16: (sx + 70, sy + 24)}
        else:
            ax = {27: hx, 28: hx}
            wrists = {15: (sx + 20 + amp[i] * wave, sy + 60), 16: (sx + 20 - amp[i] * wave, sy + 60)}
        for idx, x in ax.items():
            pts[idx] = (x, hy + 100)
            pts[idx - 2] = ((hx + x) / 2 + 15, hy + 50)          # knee, slightly forward
        pts.update(wrists)
        for idx in (13, 14):                                      # elbow bent off the arm line
            wx, wy = wrists[idx + 2]
            pts[idx] = ((sx + wx) / 2, (sy + wy) / 2 + 12)
        for idx, (x, y) in pts.items():
            lm[i, idx] = [(W - x if mirror else x) / W, y / H, 0., 1.]
    if zoom != 1.:
        centre = np.array([lm[0, 23, 0], .55])
        lm[:, :, :2] = centre + (lm[:, :, :2] - centre) * zoom
    if jitter_px:
        rng = rng or np.random.default_rng(0)
        lm[:, :, 0] += rng.normal(0, jitter_px / W, lm.shape[:2])
        lm[:, :, 1] += rng.normal(0, jitter_px / H, lm.shape[:2])
    lm[~detected] = np.nan
    meta = dict(width=W, height=H, fps=FPS, decoded_frames=n, source_sha256="c" * 64)
    return PoseData(lm, detected, meta, Path("synthetic.npz"))
