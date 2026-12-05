"""Bounded interpolation and smoothing that never bridge unfilled gaps."""
import numpy as np
from scipy.signal import savgol_filter


def finite_runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def interpolate_short_gaps(values, max_gap_frames):
    """Fill only internal gaps <= limit. No edge extrapolation; return fill mask."""
    if max_gap_frames < 0:
        raise ValueError("max_gap_frames must be nonnegative")
    result = np.asarray(values, dtype=float).copy()
    if result.ndim != 1:
        raise ValueError("Expected one-dimensional signal")
    result[~np.isfinite(result)] = np.nan
    filled = np.zeros(result.size, dtype=bool)
    for start, end in finite_runs(~np.isfinite(result)):
        if start > 0 and end < result.size and end - start <= max_gap_frames:
            result[start:end] = np.linspace(result[start - 1], result[end], end - start + 2)[1:-1]
            filled[start:end] = True
    return result, filled


def smooth_finite_runs(values, fps, seconds=0.33):
    """Savitzky-Golay per finite run; short runs unchanged, missing samples retained."""
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("FPS and smoothing duration must be positive and finite")
    result = np.asarray(values, dtype=float).copy()
    window = max(5, round(seconds * fps))
    window += 1 - window % 2
    for start, end in finite_runs(np.isfinite(result)):
        size = min(window, (end - start) if (end - start) % 2 else end - start - 1)
        if size >= 5:
            result[start:end] = savgol_filter(result[start:end], size, 2)
    return result
