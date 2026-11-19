"""Penn ingestion tests use explicitly constructed MAT fixtures, not accuracy claims."""
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.io import savemat
from hyrox.refinement.data import PoseSequence,validate_splits
from hyrox.refinement.penn_action import (read_labels,sequence_from_labels,inventory,
                                         split_records,make_test_plans,PENN_INDICES)
from hyrox.refinement.experiment import synthetic_sequence,create_synthetic_dataset,run_experiment
from hyrox.refinement.preparation import temporal_index


def mat_fixture(path,n=80):
    d=dict(x=np.tile(np.arange(13)+10.,(n,1)),y=np.full((n,13),40.),
           visibility=np.ones((n,13),np.uint8),dimensions=[100,120,n],nframes=n,
           action='squat',pose='front',train=1,bbox=np.tile([1,1,100,100],(n,1)))
    savemat(path,d);return d


def test_mapping_origin_identity_and_timebase_are_explicit(tmp_path):
    path=tmp_path/'0001.mat';mat_fixture(path)
    seq=sequence_from_labels(path,'0001')
    np.testing.assert_equal(seq.xy[0,:,0],np.array(PENN_INDICES)+9)
    np.testing.assert_equal(seq.xy[0,:,1],39)
    assert seq.metadata['athlete_id'] is None
    assert seq.metadata['subject_identity_available'] is False
    assert seq.metadata['timebase']=='frame_index' and seq.metadata['fps_known'] is False


def test_visibility_and_outside_image_never_become_supervised_points(tmp_path):
    path=tmp_path/'0001.mat';d=mat_fixture(path)
    d['visibility'][1,9]=0;d['x'][2,9]=0;savemat(path,d)
    seq=sequence_from_labels(path,'0001')
    assert not seq.observed[1,2] and not seq.observed[2,2]
    assert seq.visibility[2,2]==1 and seq.xy[2,2,0]==-1


def test_unknown_subject_requires_explicit_clip_group_scope():
    seq=synthetic_sequence(0,0)
    with pytest.raises(ValueError,match='athlete_id'):
        replace(seq,metadata=dict(seq.metadata,athlete_id=None))


def test_unknown_subject_does_not_disable_recording_or_duplicate_group_checks():
    a=synthetic_sequence(0,0);b=synthetic_sequence(1,0)
    def scoped(seq,group):
        return replace(seq,metadata=dict(seq.metadata,athlete_id=None,
            subject_identity_available=False,split_unit='clip_group',leakage_group=group))
    a,b=scoped(a,'shared'),scoped(b,'shared')
    with pytest.raises(ValueError,match='leakage'):validate_splits([(a,'train'),(b,'test')])
    validate_splits([(a,'train'),(scoped(b,'different'),'test')])


def test_missing_frames_are_reported_not_synthesized(tmp_path):
    (tmp_path/'labels').mkdir();(tmp_path/'frames'/'0001').mkdir(parents=True)
    mat_fixture(tmp_path/'labels'/'0001.mat')
    assert inventory(tmp_path)['issues']


@pytest.mark.parametrize('field,value',[('train',0),('visibility',np.ones((80,12))),('dimensions',[100,120,79])])
def test_invalid_annotations_rejected(tmp_path,field,value):
    path=tmp_path/'0001.mat';d=mat_fixture(path);d[field]=value;savemat(path,d)
    with pytest.raises(ValueError):read_labels(path)


def test_official_test_preserved_duplicate_train_dropped_and_val_groups_disjoint():
    records=[dict(clip=str(i),official_split='test' if i==0 else 'train') for i in range(8)]
    groups={str(i):str(i) for i in range(8)};groups['1']='0';groups['3']='2'
    assigned,report=split_records(records,groups)
    assert assigned['0']=='test' and '1' not in assigned
    assert assigned['2']==assigned['3']
    assert report['cross_subject'] is False
    assert assigned==split_records(records,groups)[0]


def test_ineligible_real_visibility_patterns_logged():
    seq=synthetic_sequence(0,0);obs=seq.observed.copy();obs[:,1:4]=False
    seq=replace(seq,observed=obs)
    plans,skipped=make_test_plans([(seq,seq,'test')],5810)
    assert len(plans)==12 and len(skipped)==12
    assert all(p.side=='right' for p in plans)


def test_frame_index_experiment_never_reports_fabricated_seconds(tmp_path):
    s=synthetic_sequence(0,0)
    s=replace(s,metadata=dict(s.metadata,timebase='frame_index',fps_known=False))
    plans,_=make_test_plans([(s,s,'test')],5810)
    rows=run_experiment(tmp_path,[(s,s,'test')],fixed_plans=plans[:1],bounded_max_gap_frames=4)
    assert all(r['gap_seconds'] is None for r in rows)
    assert next(r for r in rows if r['method']=='bounded')['joint_recovered']==0


def test_pytorch_windows_preserve_masks_and_independent_targets(tmp_path):
    torch=pytest.importorskip('torch')
    from hyrox.refinement.torch_data import MaskedWindowDataset
    pairs=create_synthetic_dataset(tmp_path)
    path=tmp_path/'windows.json';path.write_text(json.dumps(dict(windows=temporal_index(pairs))))
    dataset=MaskedWindowDataset(tmp_path/'dataset_manifest.json',path,'train')
    item=dataset[0]
    assert item['x'].shape==(63,8,5) and item['y'].shape==(63,8,2)
    assert item['x'].dtype==torch.float32 and item['hidden'].dtype==torch.bool
    assert item['hidden'].sum()>0
    assert (item['x'][item['hidden']][:,:2]==0).all()
    assert torch.equal(item['loss_mask'],item['hidden'] & item['label_valid'])
    assert not item['observed'][item['hidden']].any()
    assert torch.isfinite(item['x']).all() and torch.isfinite(item['y']).all()
