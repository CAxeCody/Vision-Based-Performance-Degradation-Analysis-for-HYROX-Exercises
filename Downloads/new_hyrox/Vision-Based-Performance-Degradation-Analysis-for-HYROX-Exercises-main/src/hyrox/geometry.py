"""2D image geometry. Inputs to angle_deg must share an isotropic coordinate space."""
import math


def angle_deg(a, b, c):
    """Angle ABC in degrees; unavailable/degenerate observations return NaN."""
    if any(p is None for p in (a, b, c)):
        return math.nan
    if any(len(p) != 2 for p in (a, b, c)):
        raise ValueError("Expected 2D points")
    if not all(math.isfinite(v) for p in (a, b, c) for v in p):
        return math.nan
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])
    denom = math.hypot(*u) * math.hypot(*v)
    if denom < 1e-12:
        return math.nan
    cosine = sum(x * y for x, y in zip(u, v)) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def pixel_point(landmark, width, height, min_visibility=0.5):
    """Landmark is [x_norm,y_norm,z_model,visibility]; never alter cached values."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    x, y, _, visibility = landmark
    if not all(math.isfinite(v) for v in (x, y, visibility)) or visibility < min_visibility:
        return None
    return (x * width, y * height)


def landmark_angle(landmarks, indices, width, height, min_visibility=0.5):
    return angle_deg(*(pixel_point(landmarks[i], width, height, min_visibility)
                       for i in indices))
