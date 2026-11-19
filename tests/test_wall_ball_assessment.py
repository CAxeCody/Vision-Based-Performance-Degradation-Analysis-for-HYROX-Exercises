"""Evidence joins and semantic labels; synthetic fixtures are not accuracy data."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from hyrox.pose import PoseData
from hyrox.exercises.wall_ball_assessment import (assess_integrated, join_reviews,
    validate_analysis, align_ball_rows, height_return_evidence, depth_status)
from hyrox.exercises.wall_ball_depth import DepthModel, depth_features, FEATURES, CLASSES, MEANINGS
from hyrox.exercises.wall_ball_depth import decision_color
from hyrox.exercises.wall_ball_validity import pose_proxies


def scene():
    lm = np.full((40,33,4),np.nan)
    for ids in ((11,13,15,23,25,27),(12,14,16,24,26,28)):
        for j,xy in zip(ids,[(.3,.2),(.4,.1),(.5,.05),(.3,.7),(.5,.6),(.5,.9)]):
            lm[:,j] = [*xy,0.,.99]
    pose = PoseData(lm,np.ones(40,dtype=bool),dict(width=400,height=200,fps=30.,
        source_sha256='a'*64,decoded_frames=40),Path('synthetic.npz'))
    analysis = SimpleNamespace(video_id='a'*16,run_id='fixture',pose_variant='raw',
        repetitions=[dict(rep_id=1,start_frame=0,end_frame=40)],
        exercise_result=SimpleNamespace(supplements=[SimpleNamespace(filename='wall_ball_repetitions.csv',
            rows=[dict(rep_id=1,bottom_frame=10)])]))
    return pose,analysis


class RedModel:
    sha256 = 'fixture-not-trained'
    def predict(self,x):
        return dict(color='red',scores={'red':.8,'yellow':.15,'green':.05},margin=.65)


def review(check='squat_depth',label='yellow',**kwargs):
    return dict(evidence_id='review-'+check,check=check,label=label,bottom_frame=10,evidence_frame=10,
                reviewer='test reviewer',reason='Synthetic test review',**kwargs)


def document(*items):
    return dict(version=1,video_sha256='a'*64,reviews=list(items))


def ball_rows():
    return [dict(frame_index=f,timestamp_s=f/30,rep_id=999,center_x=100.,center_y=float(50+abs(f-24)*3),
                 bbox_x=95.,bbox_y=float(45+abs(f-24)*3),bbox_w=10.,bbox_h=10.,tracking_confidence=.9,
                 missing_detection=False,track_segment=1,source='image_template_match',
                 direction='UP' if f<=24 else 'DOWN') for f in range(40)]


TARGET = dict(status='VISIBLE_REGION',bbox=[90,45,30,20],correct_target_verified=True)


@pytest.mark.parametrize('color,state',[('green','Valid'),('yellow','Valid'),('red','No Rep'),('Unverified','Unverified')])
def test_depth_meaning(color,state):
    assert depth_status(color)==state


@pytest.mark.parametrize('scores,raw,color',[
    ((.5065155370927742,.48223249233704585,.011251970570179938),'red','yellow'),
    ((.8,.15,.05),'red','red'),((.47,.35,.18),'red','red'),
    ((.5,.01,.49),'red','red'),((.1,.7,.2),'yellow','yellow'),((.1,.2,.7),'green','green')])
def test_narrow_red_yellow_calibration(scores,raw,color):
    scores=dict(zip(CLASSES,scores))
    result=decision_color(scores)
    assert result['raw_color']==raw and result['color']==color
    assert decision_color(scores,0)['color']==raw


@pytest.mark.parametrize('margin',[-.01,1.1,float('nan'),float('inf')])
def test_invalid_decision_margin(margin):
    with pytest.raises(ValueError):decision_color(dict(red=.5,yellow=.49,green=.01),margin)


def test_local_calibration_without_manual_override():
    from hyrox.pose import load_pose_cache
    from run_wall_ball_assessment import existing_analysis
    root=Path(__file__).resolve().parents[1]
    checkpoint=root/'outputs/models/depth_semantic_v1/semantic_mlp_seed5810_final.pt'
    cache=root/'outputs/pose_cache/pose-a8bdd2b3186dea1dd85e52f7cbc7b7b0255ce0aa9bdd137f74b4ebeacbbe355c.npz'
    run=root/'outputs/integration_inputs/wb259838_20261118T180945Z-2d1f63e9'
    if not checkpoint.exists() or not cache.exists() or not run.exists():pytest.skip('Optional local calibration assets absent')
    pytest.importorskip('torch')
    pose=load_pose_cache(cache);analysis=existing_analysis(run,pose)
    model=DepthModel(checkpoint)
    row=assess_integrated(pose,analysis,model=model,view_reviewed=True).rows[6]
    assert row['bottom_frame']==366 and row['depth_model_raw_color']=='red'
    assert row['depth_color']=='yellow' and row['depth_source']=='mlp' and row['squat_depth_status']=='Valid'
    assert row['overall_validity']=='Unverified'  # missing ball evidence is separate
    old=DepthModel(checkpoint,red_yellow_margin=0)
    assert assess_integrated(pose,analysis,model=old,view_reviewed=True).rows[6]['depth_color']=='red'


def test_human_yellow_overrides_red_without_rewriting_prediction():
    pose,a=scene();before=pose.landmarks.copy();reps=deepcopy(a.repetitions)
    r=assess_integrated(pose,a,model=RedModel(),view_reviewed=True,review_document=document(review())).rows[0]
    assert (r['depth_model_color'],r['depth_color'],r['squat_depth_status'])==('red','yellow','Valid')
    assert r['depth_score_red']==.8 and r['depth_source']=='human_review'
    assert r['overall_validity']=='Unverified' and r['target_contact_status']=='Unverified'
    assert np.array_equal(before,pose.landmarks,equal_nan=True) and a.repetitions==reps


@pytest.mark.parametrize('label,expected',[('red','No Rep'),('yellow','Unverified'),('green','Unverified'),('Unverified','Unverified')])
def test_depth_failure_dominates_missing_target(label,expected):
    pose,a=scene()
    assert assess_integrated(pose,a,review_document=document(review(label=label))).rows[0]['overall_validity']==expected


def test_missing_pose_or_unreviewed_view_is_not_yellow():
    pose,a=scene()
    assert assess_integrated(pose,a,model=RedModel()).rows[0]['depth_color']=='Unverified'
    pose.landmarks[:]=np.nan;pose.detected[:]=False
    assert assess_integrated(pose,a,model=RedModel(),view_reviewed=True).rows[0]['depth_color']=='Unverified'
    assert assess_integrated(pose,a,review_document=document(review())).rows[0]['depth_color']=='yellow'


def test_exact_join_does_not_attach_excluded_candidate_to_neighbor():
    pose,a=scene();item=review();item['bottom_frame']=11
    joined,audit=join_reviews(document(item),pose,a,validate_analysis(pose,a))
    assert joined=={} and audit[0]['join_status']=='UNMATCHED_BOTTOM' and audit[0]['matched_rep_id'] is None


@pytest.mark.parametrize('mutate',[
    lambda d:d.update(video_sha256='b'*64),lambda d:d.update(run_id='wrong'),
    lambda d:d['reviews'][0].update(evidence_frame=40),lambda d:d['reviews'][0].update(rep_id=2),
    lambda d:d['reviews'][0].update(reviewer=''),lambda d:d['reviews'].append(deepcopy(d['reviews'][0])),
    lambda d:d['reviews'][0].update(bottom_frame=10.5)])
def test_bad_review_rejected(mutate):
    pose,a=scene();d=document(review());mutate(d)
    with pytest.raises(ValueError):assess_integrated(pose,a,review_document=d)


def test_duplicate_rep_check_even_with_unique_evidence_ids_rejected():
    pose,a=scene();b=review();b['evidence_id']='second'
    with pytest.raises(ValueError):assess_integrated(pose,a,review_document=document(review(),b))


def test_project_target_proxy_does_not_confirm_contact():
    pose,a=scene()
    r=assess_integrated(pose,a,review_document=document(review()),ball_rows=ball_rows(),target=TARGET,view_reviewed=True).rows[0]
    assert r['project_validity']=='Valid' and r['strict_overall_validity']=='Unverified'
    assert not r['confirmed_contact'] and r['contact_evidence']=='Possible Contact'
    assert 'gravity' in r['reason']
    strict=assess_integrated(pose,a,review_document=document(review()),ball_rows=ball_rows(),target=TARGET,view_reviewed=True,policy='strict').rows[0]
    assert strict['overall_validity']=='Unverified'


@pytest.mark.parametrize('mode',['target_not_visible','target_unreviewed','track_gap','segment_break','low_score','csrt','false_box','no_return'])
def test_ball_failure_is_unknown_not_miss(mode):
    pose,a=scene();rows=ball_rows();target=deepcopy(TARGET)
    if mode=='target_not_visible':target=dict(status='TARGET_NOT_VISIBLE',bbox=None)
    elif mode=='target_unreviewed':target['correct_target_verified']=False
    elif mode=='track_gap':rows=[r for r in rows if r['frame_index']!=24]
    elif mode=='segment_break':
        for r in rows:r['track_segment']=1 if r['frame_index']<24 else 2
    elif mode=='low_score':
        for r in rows:r['tracking_confidence']=.4
    elif mode=='csrt':
        for r in rows:r['source']='csrt'
    elif mode=='false_box':
        for r in rows:r.update(center_x=300.,bbox_x=295.)
    elif mode=='no_return':
        for r in rows:r.update(direction='UP',center_y=float(150-r['frame_index']*3),bbox_y=float(145-r['frame_index']*3))
    assert height_return_evidence(rows,a.repetitions[0],10,target,30)['status']=='Unverified'


def test_strict_four_reviews_and_project_target_label():
    pose,a=scene()
    docs=document(review(),review('target_contact','criterion_met',correct_target_verified=True),
                  review('extension','Valid'),review('rule_context','Valid'))
    row=assess_integrated(pose,a,review_document=docs).rows[0]
    assert row['project_validity']=='Valid' and row['strict_overall_validity']=='Unverified'
    docs['reviews'][1]['label']='confirmed_contact'
    row=assess_integrated(pose,a,review_document=docs).rows[0]
    assert row['strict_overall_validity']=='Valid' and row['confirmed_contact']
    docs['reviews'][1]['correct_target_verified']=False
    with pytest.raises(ValueError):assess_integrated(pose,a,review_document=docs)


def test_ball_timebase_rep_remap_and_boundary():
    pose,a=scene();a.repetitions[0]['end_frame']=30
    rows=align_ball_rows(ball_rows(),pose,a)
    assert rows[29]['rep_id']==1 and rows[30]['rep_id'] is None
    rows[0]['timestamp_s']=1
    with pytest.raises(ValueError):align_ball_rows(rows,pose,a)
    rows=ball_rows();rows[0]['center_x']=390
    with pytest.raises(ValueError):align_ball_rows(rows,pose,a)


def test_features_never_fabricate_boundary_context_or_missing_pose():
    pose,_=scene();p=pose_proxies(pose)
    assert depth_features(p,2,40,30)[0] is None
    x,quality=depth_features(p,10,40,30)
    assert x.shape==(6,) and quality['coverage']==1
    pose.landmarks[:,[23,24],3]=.1
    assert depth_features(pose_proxies(pose),10,40,30)[0] is None


def test_semantic_model_contract_and_yellow(tmp_path):
    torch=pytest.importorskip('torch');nn=torch.nn
    model=nn.Sequential(nn.Linear(6,8),nn.ReLU(),nn.Dropout(.1),nn.Linear(8,4),nn.ReLU(),nn.Linear(4,3))
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model[-1].bias[1]=3
    ck=dict(classes=list(CLASSES),label_semantics=MEANINGS,features=list(FEATURES),
        normalization=dict(mean=[0.]*6,scale=[1.]*6),state_dict=model.state_dict())
    path=tmp_path/'fixture.pt';torch.save(ck,path)
    assert DepthModel(path).predict(np.zeros(6,dtype=np.float32))['color']=='yellow'
    ck['classes']=['insufficient','sufficient'];torch.save(ck,path)
    with pytest.raises(ValueError,match='three-class'):DepthModel(path)


def test_empty_reps_and_frozen_run_identity(tmp_path):
    from run_wall_ball_assessment import existing_analysis
    pose,a=scene();pose.cache_path=tmp_path/'cache';pose.cache_path.write_bytes(b'fixture')
    from hyrox.pose import file_hash
    manifest=dict(exercise='wall_ball',pose_variant='raw',video_id=a.video_id,run_id=a.run_id,
        raw_cache_sha256=file_hash(pose.cache_path),raw_pose_metadata=pose.metadata)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'repetitions.csv').write_text('video_id,run_id,exercise,rep_id,start_frame,end_frame\n')
    (tmp_path/'wall_ball_repetitions.csv').write_text('video_id,run_id,exercise,rep_id,bottom_frame\n')
    frozen=existing_analysis(tmp_path,pose)
    assert assess_integrated(pose,frozen).rows==[]
    pose.cache_path.write_bytes(b'changed')
    with pytest.raises(ValueError):existing_analysis(tmp_path,pose)


def test_sparse_tracking_coverage_uses_rep_duration():
    pose,a=scene()
    rows=[r for r in ball_rows() if r['frame_index']%2==0]
    result=assess_integrated(pose,a,ball_rows=rows,target=TARGET)
    assert result.contact_rows[0]['candidate_coverage']==.5
    assert result.contact_rows[0]['frames']==40


def test_missing_ball_with_stale_coordinates_rejected():
    pose,a=scene();rows=ball_rows();rows[0]['missing_detection']=True
    with pytest.raises(ValueError,match='stale'):align_ball_rows(rows,pose,a)


def test_real_cached_cli_preserves_shared_outputs_and_frozen_reps(tmp_path,monkeypatch):
    """Optional local cache regression; no video decoding or pose estimation."""
    import csv
    from hyrox.pose import load_pose_cache,file_hash
    from hyrox.pipeline import analyze_pose,export_analysis
    import run_wall_ball_assessment as cli
    root=Path(__file__).resolve().parents[1]
    poses=[load_pose_cache(p) for p in (root/'outputs/pose_cache').glob('pose-*.npz')]
    pose=next((p for p in poses if p.metadata.get('source_name')=='wall_ball1.mp4'),None)
    if pose is None:pytest.skip('Optional local Wall Ball cache unavailable')
    raw_hash=file_hash(pose.cache_path)
    baseline=analyze_pose(pose,'wall_ball');assert len(baseline.repetitions)==3
    source=export_analysis(baseline,pose,tmp_path/'baseline')
    original={p.name:file_hash(p) for p in source.iterdir()}
    def forbidden(*a,**kw):raise AssertionError('Must not estimate pose or re-segment frozen reps')
    monkeypatch.setattr(cli,'get_pose',forbidden)
    output=cli.main(['--pose-cache',str(pose.cache_path),'--output-root',str(tmp_path/'full')])
    for name in ('frames.csv','repetitions.csv','wall_ball_frames.csv','wall_ball_repetitions.csv'):
        with (source/name).open(newline='') as f:left=list(csv.DictReader(f))
        with (output/name).open(newline='') as f:right=list(csv.DictReader(f))
        for rows in (left,right):
            for row in rows:row.pop('run_id')
        assert left==right,name
    assert (source/'events.json').read_bytes()==(output/'events.json').read_bytes()
    assert (source/'reliability.json').read_bytes()==(output/'reliability.json').read_bytes()
    monkeypatch.setattr(cli,'analyze_pose',forbidden)
    for _ in range(2):
        frozen=cli.main(['--pose-cache',str(pose.cache_path),'--analysis-dir',str(source),'--output-root',str(tmp_path/'frozen')])
        assert not (frozen/'repetitions.csv').exists()
        with (frozen/'validity.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==3 and all(r['run_id']==baseline.run_id for r in rows)
    assert original=={p.name:file_hash(p) for p in source.iterdir()}
    assert raw_hash==file_hash(pose.cache_path)
