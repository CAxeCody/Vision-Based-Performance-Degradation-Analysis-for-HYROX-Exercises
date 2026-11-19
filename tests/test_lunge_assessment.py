"""MLP mechanics and evidence gates; synthetic labels are never real training data."""
import copy
import json
import numpy as np
import pytest
from hyrox.semantic_mlp import initialize,forward,loss_gradients,train,SemanticMLP
from hyrox.exercises.sandbag_lunge_depth import FEATURES,CLASSES,MEANINGS,FEATURE_VERSION,frame_proxies,depth_features
from hyrox.exercises.sandbag_lunge_assessment import assess,load_model
from hyrox.pipeline import analyze_pose
from hyrox.exports import write_json
from test_sandbag_lunge import alternating_pose
from train_lunge_depth_mlp import training_rows,classification_metrics,run as train_run
from run_lunge_assessment import run as assess_run


def labeled_rows():
    rng = np.random.default_rng(1)
    rows = []
    for split,groups in [('train',2),('validation',1),('test',1)]:
        for group in range(groups):
            for i,label in enumerate(CLASSES):
                for k in range(4):
                    x = rng.normal(0,.05,6)
                    x[i] += 3
                    r = dict(sample_id=f'{split}:{group}:{i}:{k}',video='synthetic',video_sha256=f'{split}-{group}',
                        source_group=f'{split}-{group}',subject_id=f'{split}-{group}',split=split,bottom_frame=i*10+k,
                        feature_version=FEATURE_VERSION,label=label,complete='yes',feature_status='usable',
                        view_reviewed='yes',reviewer='synthetic_test_fixture',label_reason='synthetic interface test only')
                    r.update(dict(zip(FEATURES,x.tolist())))
                    rows.append(r)
    return rows


def test_gradient_matches_independent_finite_differences():
    weights = initialize(23)
    x = np.random.default_rng(3).normal(size=(7,6))
    y = np.array([0,1,2,1,0,2,2])
    class_weights = np.array([1.,2.,3.])
    _,grads = loss_gradients(x,y,weights,class_weights)
    for block in range(6):
        index = tuple(0 for _ in weights[block].shape)
        old = weights[block][index]
        weights[block][index] = old+1e-6
        plus,_ = loss_gradients(x,y,weights,class_weights)
        weights[block][index] = old-1e-6
        minus,_ = loss_gradients(x,y,weights,class_weights)
        weights[block][index] = old
        assert grads[block][index] == pytest.approx((plus-minus)/2e-6,abs=1e-7)


def test_train_only_scaling_reload_and_grouped_holdout(tmp_path):
    import csv
    rows = labeled_rows()
    # Holdout is shifted; normalization must still use training only.
    rows[-1][FEATURES[0]] += 50
    dataset = tmp_path/'synthetic.csv'
    with dataset.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    out = train_run(dataset,tmp_path/'model',epochs=100)
    ck = json.loads((out/'lunge_depth_mlp.json').read_text())
    fitting = np.asarray([[r[k] for k in FEATURES] for r in rows if r['split']=='train'])
    np.testing.assert_allclose(ck['normalization']['mean'],fitting.mean(axis=0))
    model = load_model(out/'lunge_depth_mlp.json')
    x = fitting[0]
    a,b = model.predict(x),load_model(out/'lunge_depth_mlp.json').predict(x)
    assert a==b and sum(a['scores'].values())==pytest.approx(1.)
    assert ck['parameters']==107
    history = (out/'training_history.csv').read_text().splitlines()
    assert float(history[-1].split(',')[1]) < float(history[1].split(',')[1])
    with pytest.raises(FileExistsError):train_run(dataset,out,epochs=1)


@pytest.mark.parametrize('field',['source_group','subject_id','video_sha256'])
def test_linked_groups_cannot_leak_across_splits(field):
    rows = labeled_rows()
    rows[-1][field] = rows[0][field]
    rows[-1]['bottom_frame'] = 999
    with pytest.raises(ValueError,match='leakage'):training_rows(rows)


def test_unlabeled_realistic_template_does_not_train_or_make_negative_examples():
    rows = labeled_rows()
    for r in rows:r['label']=''
    with pytest.raises(ValueError,match='No usable human'):training_rows(rows)
    rows = labeled_rows()
    rows[0]['feature_status']='insufficient_bilateral_depth_observations'
    good,excluded = training_rows(rows)
    assert len(good)==len(rows)-1 and excluded[0]['reason']=='unusable_pose_features'
    rows[1]['reviewer']=''
    with pytest.raises(ValueError,match='review'):training_rows(rows)


def test_lunge_contract_rejects_wall_ball_and_nonfinite_checkpoint(tmp_path):
    weights,norm,_ = train(np.eye(6)[[0,1,2,0,1,2]],np.array([0,1,2,0,1,2]),epochs=1)
    ck = dict(format='numpy_semantic_mlp_v1',architecture=[6,8,4,3],exercise='wall_ball',feature_version=FEATURE_VERSION,
        features=list(FEATURES),classes=list(CLASSES),label_semantics=MEANINGS,seed=5810,
        normalization=norm,weights=[w.tolist() for w in weights])
    p = tmp_path/'wrong.json';write_json(p,ck)
    with pytest.raises(ValueError,match='Incompatible'):load_model(p)
    ck['exercise']='sandbag_lunge';ck['normalization']['scale'][0]=0
    p = tmp_path/'bad.json';write_json(p,ck)
    with pytest.raises(ValueError,match='normalization'):load_model(p)


def test_observed_features_edges_occlusion_and_anisotropic_scaling():
    pose = alternating_pose()
    before = pose.landmarks.copy()
    proxies = frame_proxies(pose)
    x,q = depth_features(proxies,30,len(pose.landmarks),30.)
    assert x.shape==(6,) and q['coverage']==1
    np.testing.assert_equal(before,pose.landmarks)
    assert depth_features(proxies,0,len(pose.landmarks),30.)[0] is None
    pose.landmarks[24:37,27,1]=1.1
    assert depth_features(frame_proxies(pose),30,len(pose.landmarks),30.)[0] is None


def test_missing_checkpoint_and_view_review_abstain_without_changing_reps():
    pose = alternating_pose();a = analyze_pose(pose,'sandbag_lunge')
    before = copy.deepcopy(a.repetitions)
    class Fake:
        sha256='fake'
        def predict(self,x):return dict(color='green',scores=dict(red=.1,yellow=.2,green=.7),margin=.5)
    rows,_,_,trends = assess(pose,a,model=Fake())
    assert all(r['depth_color']=='Unverified' for r in rows)
    rows,_,_,_ = assess(pose,a,view_reviewed=True)
    assert all(r['reason']=='no_lunge_checkpoint' for r in rows)
    rows,_,_,_ = assess(pose,a,model=Fake(),view_reviewed=True)
    assert all(r['depth_color']=='green' and r['overall_validity']=='unverified' for r in rows)
    assert all(r['status']=='insufficient_same_side_repetitions' for r in trends)
    assert before==a.repetitions


def test_cache_export_preserves_raw_cache_and_common_validity(tmp_path):
    pose = alternating_pose();pose.cache_path=tmp_path/'raw.npz'
    pose.cache_path.write_bytes(b'synthetic-cache-test')
    out = assess_run(pose,tmp_path/'output',view_reviewed=True)
    assert pose.cache_path.read_bytes()==b'synthetic-cache-test'
    assert (out/'lunge_depth_assessment.csv').exists()
    manifest=json.loads((out/'lunge_assessment_manifest.json').read_text())
    assert not manifest['segmentation_changed'] and manifest['checkpoint'] is None


def test_missing_holdout_classes_do_not_support_macro_claims():
    m = classification_metrics([dict(label='green',prediction='green')])
    assert m['accuracy']==1 and m['macro_f1_all_classes'] is None
    assert not m['all_classes_in_reference']


def test_long_sequence_groups_alternating_legs_before_comparing():
    pose = alternating_pose()
    pose.landmarks = np.tile(pose.landmarks,(6,1,1))
    pose.detected = np.tile(pose.detected,6)
    pose.metadata['decoded_frames']=len(pose.landmarks)
    a = analyze_pose(pose,'sandbag_lunge')
    _,_,temporal,trends = assess(pose,a)
    assert len(temporal)==12
    assert all(t['usable_repetitions']==6 for t in trends)
    assert all(t['status']=='descriptive_comparison_available' for t in trends)
    for t in trends:
        assert abs(t['ascent_s']['absolute_change'])<1e-8


def test_overlay_decodes_all_frames_and_preserves_input(tmp_path):
    import cv2
    from hyrox.pose import file_hash
    from hyrox.exercises.sandbag_lunge_overlay import render
    pose = alternating_pose()
    video = tmp_path/'synthetic.mp4'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30.,(480,360))
    assert writer.isOpened()
    for _ in pose.landmarks:writer.write(np.zeros((360,480,3),np.uint8))
    writer.release()
    pose.metadata['source_sha256']=file_hash(video)
    pose.cache_path=tmp_path/'raw.npz';pose.cache_path.write_bytes(b'fixture')
    out = assess_run(pose,tmp_path/'out')
    rendered = render(video,pose,out)
    cap = cv2.VideoCapture(str(rendered))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(pose.landmarks)
    cap.release()
    assert file_hash(video)==pose.metadata['source_sha256']
    with pytest.raises(FileExistsError):render(video,pose,out)


def test_binary_task_trains_only_declared_classes_and_never_invents_red(tmp_path):
    import csv
    rows = [r for r in labeled_rows() if r['label'] in ('yellow','green')]
    dataset = tmp_path/'binary.csv'
    with dataset.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    output=train_run(dataset,tmp_path/'binary',epochs=50,task='yellow_green')
    model=load_model(output/'lunge_depth_mlp.json')
    assert model.classes==('yellow','green')
    assert model.metadata['architecture']==[6,8,4,2]
    assert not model.metadata['red_class_trained']
    prediction=model.predict([float(rows[0][k]) for k in FEATURES])
    assert set(prediction['scores'])=={'yellow','green'} and prediction['color']!='red'
    pose=alternating_pose();analysis=analyze_pose(pose,'sandbag_lunge')
    assessed,_,_,_=assess(pose,analysis,model=model,view_reviewed=True)
    assert assessed and all(r['depth_score_red'] is None for r in assessed)
    assert all('red_not_trained' in r['reason'] for r in assessed)
    with pytest.raises(ValueError,match='every declared'):
        train(np.ones((4,6)),np.zeros(4,dtype=int),n_classes=2)


def test_binary_metrics_do_not_report_absent_yellow_as_evaluated():
    metrics=classification_metrics([dict(label='green',prediction='green')],('yellow','green'))
    assert metrics['accuracy']==1 and metrics['macro_f1_all_classes'] is None
    assert metrics['per_class']['yellow']['reference_count']==0
