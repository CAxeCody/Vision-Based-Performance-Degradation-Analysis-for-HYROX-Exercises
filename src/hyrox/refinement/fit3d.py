"""Local Fit3D annotation import and camera audit; never downloads or estimates pose.

Native layout/extrinsics/distortion follow the official IMAR dataset_util.py and
visualize_lab_dataset notebook. Distortion is NOT assumed to be OpenCV's model.
Joint identity and temporal offset require explicit, release-specific review.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import uuid
import numpy as np
from ..exports import write_json
from .adapters import from_fit3d_projected, project_world_to_pixels
from .data import JOINTS, save_sequence, validate_splits
from .preparation import decimate, temporal_index


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    """File inventory only, no full annotations/video decoding, no inferred action IDs."""
    root = Path(root)
    entries = []
    for path in sorted(root.glob('train/*/joints3d_25/*.json')):
        subject, action = path.parent.parent.name, path.stem
        folder = path.parent.parent
        cameras = []
        for cam in sorted((folder/'camera_parameters').glob('*')):
            if cam.is_dir() and (cam/(action+'.json')).is_file():
                cameras.append(dict(camera=cam.name, camera_file=str(cam/(action+'.json')),
                                    video_present=(folder/'videos'/cam.name/(action+'.mp4')).is_file()))
        entries.append(dict(subject=subject, exercise=action, annotation=str(path), cameras=cameras,
                            repetition_file_present=(folder/'rep_ann.json').is_file()))
    return dict(root=str(root.resolve()), root_exists=root.is_dir(), recordings=entries,
                recording_count=len(entries), subjects=sorted({e['subject'] for e in entries}),
                status='found_native_annotations' if entries else 'no_native_training_annotations_found',
                real_baseline_status='not_run')


def project_native(points, camera):
    """X_camera = (X_world - T) @ R.T; preserve official Fit3D distortion formula.

    R/T must have matching world units (no conversion guessed). Native p is
    swapped by the official implementation; this differs from cv2.projectPoints.
    """
    points = np.asarray(points, float)
    extr = camera['extrinsics']
    R, T = np.asarray(extr['R'], float), np.asarray(extr['T'], float).reshape(-1)
    # Reuse shared camera validation and positive-depth mask.
    _, valid = project_world_to_pixels(points, np.eye(3), R, -R@T)
    cam = (points-T)@R.T
    intr = camera['intrinsics_w_distortion']
    f, c = np.asarray(intr['f'], float).reshape(-1), np.asarray(intr['c'], float).reshape(-1)
    k, p = np.asarray(intr['k'], float).reshape(-1), np.asarray(intr['p'], float).reshape(-1)[::-1]
    if f.shape != (2,) or c.shape != (2,) or k.shape != (3,) or p.shape != (2,) or not np.isfinite(np.r_[f,c,k,p]).all() or (f <= 0).any():
        raise ValueError('Expected finite native f/c (2), k (3), p (2) camera arrays')
    xy = np.full(points.shape[:-1]+(2,), np.nan)
    x = cam[valid, :2]/cam[valid, 2:3]
    r2 = (x*x).sum(axis=-1)
    radial = 1 + r2*k[0] + r2**2*k[1] + r2**3*k[2]
    tan = x@p
    xy[valid] = f*(x*(radial+tan)[:, None]+r2[:, None]*p)+c
    if not np.isfinite(xy[valid]).all():
        raise ValueError('Nonfinite projection; inspect camera units/calibration')
    return xy, valid


def _paths(root, entry):
    # Native names may contain spaces; disallow path traversal in identity tokens.
    tokens = [entry[k] for k in ('subject','exercise','camera')]
    if any(not isinstance(s,str) or not s or s in {'.','..'} or '/' in s or '\\' in s for s in tokens):
        raise ValueError('Native subject/exercise/camera must be single path components')
    subject, action, cam = tokens
    folder = Path(root)/'train'/subject
    return (folder/'joints3d_25'/(action+'.json'),
            folder/'camera_parameters'/cam/(action+'.json'),
            folder/'videos'/cam/(action+'.mp4'))


def import_recording(root, entry, joint_indices, *, target_fps=25):
    """Require exact explicit label/video offset and a manually verified joint map."""
    import cv2
    if set(joint_indices) != set(JOINTS) or len(set(joint_indices.values())) != 8 or any(type(i) is not int or not 0<=i<25 for i in joint_indices.values()):
        raise ValueError('Explicit eight unique native joint indices in [0,25) required')
    offset = entry['annotation_frame_offset']  # video index = annotation index + offset
    if type(offset) is not int or offset < 0:
        raise ValueError('Explicit nonnegative annotation_frame_offset required')
    annotation, calibration, video = _paths(root, entry)
    points = np.asarray(json.loads(annotation.read_text(encoding='utf-8'))['joints3d_25'],float)
    if points.ndim != 3 or points.shape[1:] != (25,3) or not len(points) or np.isinf(points).any():
        raise ValueError('Expected native [T,25,3]; do not silently squeeze subject dimensions')
    camera = json.loads(calibration.read_text(encoding='utf-8'))
    projected, valid = project_native(points, camera)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open RGB video: {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Decode to verify real frame count; header frame counts alone are insufficient.
        count = 0
        while True:
            ok, _ = cap.read()
            if not ok: break
            count += 1
    finally:
        cap.release()
    if not np.isfinite(fps) or not np.isclose(fps, entry['annotation_fps'], atol=1e-5, rtol=0):
        raise ValueError('Explicit annotation FPS and decoded video FPS disagree')
    if count < len(points)+offset:
        raise ValueError('Video shorter than aligned labels; fix synchronization, do not truncate silently')
    indices = [joint_indices[j] for j in JOINTS]
    recording = f"{entry['subject']}/{entry['exercise']}"
    meta = dict(dataset='Fit3D', video_id=recording+'/'+entry['camera'], athlete_id=entry['subject'],
        action=entry['exercise'], recording_id=recording, view_id=entry['camera'],
        source_type='ground_truth', is_synthetic=False, width=width, height=height, fps=float(fps),
        annotation_path=str(annotation.resolve()), calibration_path=str(calibration.resolve()),
        video_path=str(video.resolve()), annotation_sha256=digest(annotation), calibration_sha256=digest(calibration),
        video_sha256=digest(video), native_joint_indices=joint_indices, annotation_frame_offset=offset,
        native_annotation_frames=len(points), decoded_rgb_frames=count, trailing_rgb_frames=count-len(points)-offset,
        label_origin='Vicon-derived projected annotations; not MediaPipe; not image visibility',
        camera_model='official_fit3d_w_distortion', synchronization='explicit offset; visual review still required')
    sequence = from_fit3d_projected(projected[:,indices], JOINTS, meta, valid=valid[:,indices])
    return decimate(sequence, target_fps)


def overlays(sequence, output, *, seed=5810, count=6):
    """Native RGB overlays, sampled without model predictions or synthetic fallback."""
    import cv2
    output = Path(output)
    output.mkdir(exist_ok=False)
    meta = sequence.metadata
    rng = np.random.default_rng(seed)
    selected = sorted(rng.choice(len(sequence.xy),min(count,len(sequence.xy)),replace=False).tolist())
    cap = cv2.VideoCapture(meta['video_path'])
    records = []
    try:
        for index in selected:
            frame_id = meta['source_annotation_frames'][index]+meta['annotation_frame_offset']
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, image = cap.read()
            if not ok: raise ValueError(f'Cannot decode overlay frame {frame_id}')
            if image.shape[1::-1] != (meta['width'],meta['height']):
                raise ValueError('RGB geometry differs from calibration metadata')
            for j, name in enumerate(JOINTS):
                if not sequence.observed[index,j]: continue
                x,y = sequence.xy[index,j]
                # Report out-of-image landmarks without clamping them into the image.
                if 0 <= x < meta['width'] and 0 <= y < meta['height']:
                    point = (int(round(x)),int(round(y)))
                    color = (0,255,255) if name.startswith('left') else (255,255,0)
                    cv2.circle(image,point,4,color,-1)
                    cv2.putText(image,name,point,cv2.FONT_HERSHEY_SIMPLEX,.35,color,1)
            filename = f'frame_{index:06d}_native_{frame_id:06d}.png'
            with (output/filename).open('xb') as stream:
                ok, encoded = cv2.imencode('.png',image)
                if not ok: raise ValueError('Overlay encoding failed')
                stream.write(encoded.tobytes())
            records.append(dict(prepared_frame=index, rgb_frame=frame_id, filename=filename))
    finally:
        cap.release()
    write_json(output/'frames.json',records)
    return records


def prepare(root, selection, output):
    """Audits/overlays first; publish a baseline manifest only after explicit review.

    Initial review run: reviewed=false. Inspect overlays, then update the local
    selection and rerun into a NEW output directory with reviewed=true.
    """
    if selection.get('schema_version') != 'fit3d_selection.v1' or not selection.get('mapping_reference'):
        raise ValueError('Versioned selection and explicit mapping_reference required')
    if type(selection.get('reviewed')) is not bool:
        raise ValueError('Explicit reviewed boolean required')
    entries = selection['recordings']
    if not entries: raise ValueError('Select actual native recordings, no placeholders')
    if selection['reviewed'] and {e['split'] for e in entries} != {'train','val','test'}:
        raise ValueError('Reviewed experiment requires train, val, test subjects')
    pairs = []
    for entry in entries:
        seq = import_recording(root,entry,selection['joint_indices'],target_fps=selection.get('target_fps',25))
        pairs.append((seq,seq,entry['split']))
    validate_splits([(seq,split) for seq,_,split in pairs])
    windows = temporal_index(pairs,selection.get('window_length',63),selection.get('window_stride',16))
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    manifest = []
    audit = []
    for i,(seq,_,split) in enumerate(pairs):
        name = f'pose_{i:04d}.npz'
        save_sequence(output/name,seq)
        overlays(seq,output/f'overlays_{i:04d}')
        manifest.append(dict(input=name,target=name,split=split))
        in_frame = ((seq.xy[...,0]>=0)&(seq.xy[...,0]<seq.metadata['width'])&
                    (seq.xy[...,1]>=0)&(seq.xy[...,1]<seq.metadata['height'])&seq.observed)
        audit.append(dict(metadata=dict(seq.metadata),split=split,frames=len(seq.xy),
                          projected_valid_fraction=float(seq.observed.mean()),
                          in_image_fraction=float(in_frame.mean()),image_visibility='unknown, preserved as NaN'))
    write_json(output/'selection.json',selection)
    write_json(output/'audit.json',dict(sequences=audit,reviewed=selection['reviewed'],
        leakage_check='passed_subject_recording_video',real_baseline_status='not_run',
        note='Numerical validity does not establish anatomical mapping or synchronization correctness'))
    write_json(output/'temporal_windows.json',dict(schema_version='pose8_windows.v1',windows=windows,
        normalization='(xy-[width/2,height/2])/max(width,height)',
        input_shape=['B',selection.get('window_length',63),8,5],output_shape=['B',selection.get('window_length',63),8,2],
        note='Index only; apply training masks before window_tensors. Fixed test masks on full sequences.'))
    if selection['reviewed']:
        write_json(output/'dataset_manifest.json',dict(schema_version='pose8_pairs.v1',pairs=manifest))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Authorized local Fit3D root containing train/')
    parser.add_argument('--selection',type=Path,help='Explicit local recording/split/mapping JSON; otherwise inventory only')
    parser.add_argument('--output-root',type=Path,default=Path('outputs/fit3d_preparation'))
    args = parser.parse_args()
    if not args.selection:
        print(json.dumps(inventory(args.root),indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    run = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output = prepare(args.root,selection,args.output_root/run)
    print(f'Prepared: {output}; no training. Manifest exported only when reviewed=true.')
