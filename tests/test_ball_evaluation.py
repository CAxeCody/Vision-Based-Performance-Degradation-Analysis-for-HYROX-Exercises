import pytest
from hyrox.exercises.wall_ball_evaluation import selected_frames,metrics,validate_labels,iou,valid_box


def test_frame_selection_frozen_unique():
    rows=selected_frames();assert len(rows)==len({r['frame'] for r in rows})==54
    assert min(r['frame'] for r in rows)>55
    assert len({r['stratum'] for r in rows})==6
    assert {r['split'] for r in rows}=={'development','audit_test'}


def test_metrics_mislocalized_is_fp_and_fn():
    labels=[dict(frame=0,state='visible',bbox=[0,0,10,10]),dict(frame=1,state='partial',bbox=[0,0,10,10]),dict(frame=2,state='not_visible',bbox=None),dict(frame=3,state='uncertain',bbox=None)]
    m=metrics(labels,[[0,0,10,10],[30,30,10,10],[0,0,10,10],[0,0,10,10]])
    assert (m['tp'],m['fp'],m['fn'])==(1,2,1)
    assert m['precision']==pytest.approx(1/3) and m['recall']==.5
    assert m['tracking_coverage']==1 and m['matched_center_error_px']==0
    assert m['center_error_px']>20 and m['excluded_uncertain']==1


def test_missing_denominators_not_zero_accuracy():
    m=metrics([dict(frame=0,state='uncertain',bbox=None)],[None])
    assert m['precision'] is None and m['recall'] is None and m['center_error_px'] is None
    m=metrics([dict(frame=0,state='visible',bbox=[0,0,10,10])],[None])
    assert m['recall']==0 and m['tracking_coverage']==0 and m['center_error_px'] is None


def fixture():
    m=dict(video_sha256='v',manifest_sha256='m',width=100,height=100,frames=[dict(frame=1)])
    l=dict(source='human_annotation',reviewer='a',video_sha256='v',manifest_sha256='m',labels=[dict(frame=1,state='partial',bbox=[1,1,10,10])])
    return l,m


@pytest.mark.parametrize('issue',['prediction','incomplete','duplicate','wrong_video','outside','invented'])
def test_reject_invalid_ground_truth(issue):
    l,m=fixture()
    if issue=='prediction':l['source']='template_matching'
    elif issue=='incomplete':l['labels']=[]
    elif issue=='duplicate':l['labels']*=2
    elif issue=='wrong_video':l['video_sha256']='other'
    elif issue=='outside':l['labels'][0]['bbox']=[99,99,10,10]
    else:l['labels'][0]['state']='uncertain'
    with pytest.raises(ValueError):validate_labels(l,m)


def test_valid_labels_and_box_geometry():
    l,m=fixture();validate_labels(l,m)
    assert iou([0,0,10,10],[0,0,10,10])==1
    assert iou([0,0,10,10],[20,20,10,10])==0
    assert not valid_box([0,0,float('nan'),10],100,100)
