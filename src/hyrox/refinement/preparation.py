"""Dataset-independent, split-first temporal preparation. No fitting or smoothing."""
import numpy as np
from .data import PoseSequence, assert_aligned, model_input, validate_splits


def decimate(sequence, target_fps):
    """Exact-time subsampling only: e.g. 50 -> 25 Hz, never synthesized labels.

    Nonintegral ratios are rejected rather than relabeling irregular samples as CFR.
    Sampling precedes artificial masking. There is no interpolation or smoothing.
    """
    ratio = sequence.metadata['fps'] / target_fps if target_fps > 0 else np.nan
    if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), atol=1e-6, rtol=0):
        raise ValueError('Choose a positive exact divisor of native FPS; no implicit resampling')
    indices = np.arange(0, len(sequence.xy), int(round(ratio)))
    meta = dict(sequence.metadata, fps=float(target_fps), native_fps=sequence.metadata['fps'],
                source_annotation_frames=indices.tolist(), resampling='exact_decimation_no_smoothing')
    return PoseSequence(sequence.xy[indices], sequence.visibility[indices], sequence.observed[indices],
                        sequence.timestamps[indices], meta)


def temporal_index(pairs, length=63, stride=16):
    """Windows never cross a source recording/view or split; final short tails omitted."""
    if type(length) is not int or type(stride) is not int or length < 1 or stride < 1:
        raise ValueError('Positive integer window length and stride required')
    validate_splits([(s, split) for a, b, split in pairs for s in (a, b)])
    keys = [a.key for a, _, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate sequence in temporal dataset')
    rows = []
    for pair_id, (source, target, split) in enumerate(pairs):
        assert_aligned(source, target)
        for start in range(0, len(source.xy)-length+1, stride):
            rows.append(dict(pair_id=pair_id, split=split, start_frame=start,
                             end_frame=start+length, sequence_key=list(source.key)))
    return rows


def window_tensors(masked_source, target, start, stop):
    """Future TCN tensors. Caller masks INPUT first; target never enters model_input.

    Returns x [T,8,5], y [T,8,2], label_valid [T,8]. Loss masks (e.g. artificially
    hidden joints) are supplied separately, not confused with missing GT labels.
    """
    assert_aligned(masked_source, target)
    if target.metadata['source_type'] not in {'ground_truth', 'synthetic_annotation'}:
        raise ValueError('Independent annotations required for targets')
    x = model_input(masked_source, start, stop)
    center = np.array([target.metadata['width']/2, target.metadata['height']/2])
    valid = target.observed[start:stop].copy()
    y = (target.xy[start:stop]-center)/max(target.metadata['width'], target.metadata['height'])
    return x, np.where(valid[..., None], y, 0.).astype(np.float32), valid


def bottom_region_metrics(result, reference, hidden, *, frames=None, provenance=None, radius=5):
    """Recovery metrics near supplied bottoms; never an event-detection score.

    Provenance must identify independent manual events or reference-label-derived
    events. Detector predictions are not accepted as reference events.
    """
    from .evaluation import evaluate
    if frames is None:
        return dict(status='not_evaluated', reason='No annotated/reference-derived bottom frames supplied')
    if provenance not in {'manual_annotation','ground_truth_angle_derived'}:
        raise ValueError('Explicit independent event provenance required')
    assert_aligned(result.source, reference)
    if type(radius) is not int or radius < 0:
        raise ValueError('Nonnegative integer radius required')
    region = np.zeros(len(reference.xy),dtype=bool)
    for frame in frames:
        if type(frame) is not int or not 0 <= frame < len(region):
            raise ValueError('Bottom frame outside prepared sequence')
        region[max(0,frame-radius):min(len(region),frame+radius+1)] = True
    hidden = np.asarray(hidden)
    if hidden.dtype != np.bool_ or hidden.shape != reference.observed.shape:
        raise ValueError('Explicit boolean [T,8] hidden mask required')
    return dict(status='evaluated_recovery_only', event_provenance=provenance,
                radius_frames=radius, metrics=evaluate(result,reference,hidden & region[:,None]))
