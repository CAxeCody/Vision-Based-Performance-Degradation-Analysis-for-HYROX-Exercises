"""Explicit array adapters; no downloads or guesses about a dataset release's layout."""
import numpy as np
from .data import JOINTS, PoseSequence


def from_named_xy(xy, names, metadata, *, visibility=None, observed=None, timestamps=None):
    """xy is [T,J,2] in PIXELS. Metadata must identify its label/prediction origin."""
    names=list(names)
    if len(names) != len(set(names)) or any(j not in names for j in JOINTS):
        raise ValueError("Provide unique native names mapped to all eight canonical joint names")
    xy=np.asarray(xy,dtype=float)
    if xy.ndim != 3 or xy.shape[1:] != (len(names),2):
        raise ValueError("Expected [T,J,2] source coordinates")
    indices=[names.index(j) for j in JOINTS]
    canonical=xy[:,indices].copy()
    canonical[~np.isfinite(canonical).all(axis=-1)]=np.nan
    n=len(xy)
    vis=np.full((n,len(names)),np.nan) if visibility is None else np.asarray(visibility,dtype=float)
    if vis.shape != (n,len(names)):
        raise ValueError("Visibility shape mismatch")
    mask=np.isfinite(canonical).all(axis=-1)
    if observed is not None:
        supplied=np.asarray(observed)
        if supplied.dtype != np.bool_ or supplied.shape != (n,len(names)):
            raise ValueError("Observed source mask must be boolean [T,J]")
        mask &= supplied[:,indices]
    times=np.arange(n)/metadata["fps"] if timestamps is None else timestamps
    return PoseSequence(canonical,vis[:,indices],mask,times,metadata)


def from_fit3d_projected(xy, names, metadata, *, timestamps=None, valid=None):
    """Prepared Fit3D 2D projections with known native joint mapping and camera.

    Projection validity is not image visibility; visibility is unknown (NaN).
    Caller must validate annotation/camera alignment on the authorized release.
    """
    if metadata.get("source_type") != "ground_truth" or metadata.get("is_synthetic") is not False:
        raise ValueError("Fit3D adapter requires explicitly identified real annotations")
    return from_named_xy(xy,names,metadata,observed=valid,timestamps=timestamps)


def project_world_to_pixels(points, K, R, t, *, distortion=None):
    """OpenCV camera convention: X_camera = R @ X_world + t. Matching length units.

    K includes focal lengths and principal point in pixels. Optional OpenCV
    distortion coefficients apply to original distorted images. No extrinsic
    inversion, unit inference, or synthetic confidence is performed here.
    """
    points=np.asarray(points,dtype=float)
    K,R,t=(np.asarray(v,dtype=float) for v in (K,R,t))
    if points.ndim < 2 or points.shape[-1] != 3 or K.shape != (3,3) or R.shape != (3,3) or t.shape != (3,):
        raise ValueError("Invalid projection shapes")
    if not all(np.isfinite(v).all() for v in (K,R,t)) or not np.allclose(R@R.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1.,atol=1e-5):
        raise ValueError("Finite camera parameters and a proper rotation required")
    if K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):
        raise ValueError("K must contain positive pixel focal lengths and last row [0,0,1]")
    flat=points.reshape(-1,3)
    camera=flat@R.T+t
    valid=np.isfinite(camera).all(axis=-1) & (camera[:,2]>1e-8)
    output=np.full((len(flat),2),np.nan)
    if distortion is None:
        projected=camera[valid]@K.T
        output[valid]=projected[:,:2]/projected[:,2,None]
    else:
        import cv2
        coefficients=np.asarray(distortion,dtype=float).reshape(-1)
        if len(coefficients) not in {4,5,8,12,14} or not np.isfinite(coefficients).all():
            raise ValueError("Use explicit OpenCV distortion coefficients")
        if valid.any():
            output[valid]=cv2.projectPoints(camera[valid],np.zeros(3),np.zeros(3),K,coefficients)[0].reshape(-1,2)
    return output.reshape(points.shape[:-1]+(2,)),valid.reshape(points.shape[:-1])


def from_penn_action_labels(labels, metadata):
    """Prepared labels dictionary, e.g. scipy.io.loadmat output with x/y/visibility.

    Supply identity, dimensions, timestamps/FPS externally; do not infer athletes
    from clip IDs. Official labels are in the documented 13-joint order.
    """
    if metadata.get("source_type") != "ground_truth" or metadata.get("is_synthetic") is not False:
        raise ValueError("Penn Action requires explicit real annotation provenance")
    names=("head","left_shoulder","right_shoulder","left_elbow","right_elbow",
           "left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle")
    x,y=np.asarray(labels["x"]),np.asarray(labels["y"])
    vis=np.asarray(labels["visibility"],dtype=float)
    if x.ndim != 2 or x.shape[1] != 13 or x.shape != y.shape or vis.shape != x.shape:
        raise ValueError("Expected Penn Action [T,13] x/y/visibility arrays")
    return from_named_xy(np.stack([x,y],axis=-1),names,metadata,
                         visibility=vis,observed=np.isfinite(vis)&(vis>0))


def from_mediapipe(pose, metadata, min_visibility=0.5, *, timestamps=None):
    """Read-only extraction from PoseData; raw cache, z and visibility stay intact."""
    if metadata.get("source_type") != "mediapipe_prediction" or metadata.get("is_synthetic") is not False:
        raise ValueError("MediaPipe is a prediction source, not ground truth")
    if not np.isfinite(min_visibility) or not 0 <= min_visibility <= 1:
        raise ValueError("Visibility threshold must be within [0,1]")
    for key in ("width","height","fps"):
        if metadata.get(key) != pose.metadata[key]:
            raise ValueError("Metadata must match the original pose timebase and image")
    indices=[11,23,25,27,12,24,26,28]
    xy=pose.landmarks[:,indices,:2]*np.array([metadata["width"],metadata["height"]])
    vis=pose.landmarks[:,indices,3]
    observed=pose.detected[:,None] & np.isfinite(vis) & (vis>=min_visibility)
    return from_named_xy(xy,JOINTS,metadata,visibility=vis,observed=observed,timestamps=timestamps)
