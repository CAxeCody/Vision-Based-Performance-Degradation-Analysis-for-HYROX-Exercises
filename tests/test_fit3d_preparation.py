"""Constructed fixtures ONLY. These tests do not validate an actual Fit3D release."""
import json
from dataclasses import replace
import numpy as np
import pytest
from hyrox.refinement.fit3d import inventory, project_native, import_recording, prepare, overlays
from hyrox.refinement.preparation import decimate, temporal_index, window_tensors, bottom_region_metrics
from hyrox.refinement.experiment import synthetic_sequence, load_pairs
from hyrox.refinement.masking import make_plan, apply_mask
from hyrox.refinement.baselines import recover
from hyrox.refinement.data import JOINTS


def camera():
    return dict(extrinsics=dict(R=np.eye(3).tolist(),T=[[1,2,3]]),
        intrinsics_w_distortion=dict(f=[[100,120]],c=[[50,60]],k=[[.1,.01,.001]],p=[[.02,.03]]))


def test_native_projection_matches_official_formula_with_nonzero_distortion():
    c = camera()
    points = np.array([[[2,3,8],[1,2,2],[np.nan,np.nan,np.nan]]])
    projected, valid = project_native(points,c)
    x = np.array([.2,.2]); r2 = x@x
    radial = 1+.1*r2+.01*r2**2+.001*r2**3
    p = np.array([.03,.02])
    expected = np.array([100,120])*(x*(x@p+radial)+r2*p)+[50,60]
    np.testing.assert_allclose(projected[0,0],expected)
    assert valid.tolist() == [[True,False,False]]
    assert np.isnan(projected[0,1:]).all()


def test_native_extrinsic_rotation_and_translation_are_not_opencv_translation():
    c = camera()
    c['extrinsics']['R'] = [[0,-1,0],[1,0,0],[0,0,1]]
    c['intrinsics_w_distortion']['k'] = [[0,0,0]]
    c['intrinsics_w_distortion']['p'] = [[0,0]]
    xy,_ = project_native(np.array([[2,4,8]]),c)
    np.testing.assert_allclose(xy,[[-40+50,24+60]])


@pytest.mark.parametrize('change', ['rotation','focal','distortion'])
def test_invalid_native_camera_rejected(change):
    c = camera()
    if change == 'rotation': c['extrinsics']['R'][0][0] = 2
    if change == 'focal': c['intrinsics_w_distortion']['f'] = [[0,10]]
    if change == 'distortion': c['intrinsics_w_distortion']['p'] = [[np.nan,0]]
    with pytest.raises(ValueError): project_native(np.ones((2,25,3)),c)


def test_inventory_absent_and_partial_data_are_not_ready(tmp_path):
    assert inventory(tmp_path/'absent')['recording_count'] == 0
    folder = tmp_path/'train'/'FIXTURE_subject'
    (folder/'joints3d_25').mkdir(parents=True)
    (folder/'joints3d_25'/'FIXTURE_squat.json').write_text('{}')
    (folder/'camera_parameters'/'FIXTURE_camera').mkdir(parents=True)
    (folder/'camera_parameters'/'FIXTURE_camera'/'FIXTURE_squat.json').write_text('{}')
    report = inventory(tmp_path)
    assert report['subjects'] == ['FIXTURE_subject']
    assert report['recordings'][0]['cameras'][0]['video_present'] is False


def test_decimation_is_exact_no_smoothing_or_missing_fill():
    s = synthetic_sequence(0,0)
    xy = s.xy.copy(); observed=s.observed.copy()
    xy[10,2] = np.nan; observed[10,2] = False
    source = replace(s,xy=xy,observed=observed)
    sampled = decimate(source,15)
    np.testing.assert_equal(sampled.xy,source.xy[::2])
    np.testing.assert_equal(sampled.timestamps,source.timestamps[::2])
    assert not sampled.observed[5,2]
    assert sampled.metadata['source_annotation_frames'][5] == 10


@pytest.mark.parametrize('fps', [0,-1,17,60,float('nan')])
def test_resampling_rejects_implicit_irregular_timebase(fps):
    with pytest.raises(ValueError): decimate(synthetic_sequence(0,0),fps)


def test_windows_do_not_cross_sequences_splits_or_recordings():
    pairs = [(synthetic_sequence(a,v),synthetic_sequence(a,v),split)
             for a,split in [(0,'train'),(1,'val'),(2,'test')] for v in (0,1)]
    rows = temporal_index(pairs,63,16)
    assert len(rows) == 6*12
    for row in rows:
        seq,_,split = pairs[row['pair_id']]
        assert row['split'] == split and row['sequence_key'] == list(seq.key)
        assert row['end_frame']-row['start_frame'] == 63
        assert row['end_frame'] <= len(seq.xy)
    with pytest.raises(ValueError,match='leakage'):
        temporal_index([pairs[0],(pairs[1][0],pairs[1][1],'test')])
    with pytest.raises(ValueError,match='Duplicate'): temporal_index([pairs[0],pairs[0]])


def test_window_inputs_do_not_read_hidden_targets_and_keep_masks_separate():
    target = synthetic_sequence(0,0)
    corrupted,hidden = apply_mask(target,make_plan(target,20,'leg',start=25))
    x,y,valid = window_tensors(corrupted,target,0,63)
    altered = target.xy.copy(); altered[hidden] += 100
    changed = replace(target,xy=altered)
    x2,y2,_ = window_tensors(corrupted,changed,0,63)
    np.testing.assert_array_equal(x,x2)
    assert x.shape == (63,8,5) and y.shape == (63,8,2)
    assert valid.all() and not np.array_equal(y,y2)
    assert (x[hidden[:63],:2] == 0).all()
    assert (x[hidden[:63],3] == 0).all()


def native_fixture(tmp_path):
    """Tiny generated RGB + constructed JSON, NOT real Fit3D data."""
    import cv2
    entry = dict(subject='FIXTURE_subject',exercise='FIXTURE_squat',camera='FIXTURE_camera',
                 annotation_frame_offset=1,annotation_fps=50,split='train')
    folder = tmp_path/'train'/entry['subject']
    for directory in ['joints3d_25','camera_parameters/FIXTURE_camera','videos/FIXTURE_camera']:
        (folder/directory).mkdir(parents=True)
    points = np.zeros((80,25,3)); points[...,0]=1; points[...,1]=2; points[...,2]=8
    (folder/'joints3d_25'/'FIXTURE_squat.json').write_text(json.dumps(dict(joints3d_25=points.tolist())))
    (folder/'camera_parameters'/'FIXTURE_camera'/'FIXTURE_squat.json').write_text(json.dumps(camera()))
    video = folder/'videos'/'FIXTURE_camera'/'FIXTURE_squat.mp4'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),50,(128,128))
    assert writer.isOpened()
    for i in range(81): writer.write(np.full((128,128,3),i,np.uint8))
    writer.release()
    return entry,dict(zip(JOINTS,[11,4,5,6,14,1,2,3]))


def test_native_import_rgb_audit_offset_and_overlay_fixture_only(tmp_path):
    entry,mapping = native_fixture(tmp_path)
    seq = import_recording(tmp_path,entry,mapping)
    assert len(seq.xy) == 40 and seq.metadata['fps'] == 25
    assert seq.metadata['decoded_rgb_frames'] == 81
    assert np.isnan(seq.visibility).all()
    assert seq.metadata['annotation_frame_offset'] == 1
    records = overlays(seq,tmp_path/'overlays',count=3)
    assert len(records) == 3
    assert all(r['rgb_frame'] == 2*r['prepared_frame']+1 for r in records)
    assert len(list((tmp_path/'overlays').glob('*.png'))) == 3
    bad = dict(entry,annotation_fps=30)
    with pytest.raises(ValueError,match='FPS'): import_recording(tmp_path,bad,mapping)
    with pytest.raises(ValueError,match='shorter'):
        import_recording(tmp_path,dict(entry,annotation_frame_offset=2),mapping)


def test_unreviewed_import_never_publishes_baseline_manifest(tmp_path):
    entry,mapping = native_fixture(tmp_path)
    selection = dict(schema_version='fit3d_selection.v1',mapping_reference='CONSTRUCTED TEST ONLY',
                     reviewed=False,joint_indices=mapping,recordings=[entry])
    output = tmp_path/'prepared'
    prepare(tmp_path,selection,output)
    assert (output/'audit.json').is_file()
    assert not (output/'dataset_manifest.json').exists()
    with pytest.raises(FileExistsError): prepare(tmp_path,selection,output)


def test_reviewed_manifest_reuses_existing_baseline_loader(tmp_path,monkeypatch):
    import hyrox.refinement.fit3d as module
    def fake_import(root,entry,mapping,target_fps):
        return synthetic_sequence(entry['actor'],entry['view'])
    monkeypatch.setattr(module,'import_recording',fake_import)
    monkeypatch.setattr(module,'overlays',lambda *a,**kw: [])
    selection = dict(schema_version='fit3d_selection.v1',mapping_reference='MOCK TEST ONLY',reviewed=True,
        joint_indices={},recordings=[dict(actor=a,view=v,split=split)
          for a,split in [(0,'train'),(1,'val'),(2,'test')] for v in (0,1)])
    output = tmp_path/'prepared'
    prepare(tmp_path,selection,output)
    assert len(load_pairs(output/'dataset_manifest.json')) == 6


def test_bottom_region_requires_reference_and_only_scores_hidden_region():
    target = synthetic_sequence(0,0)
    source,hidden = apply_mask(target,make_plan(target,20,'leg',start=25))
    result = recover(source,'linear')
    assert bottom_region_metrics(result,target,hidden)['status'] == 'not_evaluated'
    with pytest.raises(ValueError,match='provenance'):
        bottom_region_metrics(result,target,hidden,frames=[30],provenance='detector')
    row = bottom_region_metrics(result,target,hidden,frames=[30],provenance='manual_annotation',radius=2)
    assert row['metrics']['joint_eligible'] == 5*3
    assert row['status'] == 'evaluated_recovery_only'
