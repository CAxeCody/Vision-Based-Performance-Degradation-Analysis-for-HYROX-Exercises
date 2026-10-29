"""Common exercise contract tests, without legacy data or motion-specific events."""
from pathlib import Path
from types import SimpleNamespace
import builtins
import json
import subprocess
import sys
import numpy as np
import pytest
from hyrox.contracts import Options, ExerciseResult, Supplement
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.exercises import get_exercise
from hyrox.pose import PoseData, load_pose_cache
from hyrox.schemas import IDENTITY


def pose_fixture():
    landmarks = np.full((30,33,4), np.nan)
    for idx,xy in {11:(.4,.1),23:(.5,.4),25:(.4,.6),27:(.5,.9)}.items():
        landmarks[:,idx] = [*xy,0.,1.]
    return PoseData(landmarks,np.ones(30,dtype=bool),
        dict(width=200,height=100,fps=30.,decoded_frames=30,source_sha256='a'*64),Path('synthetic.npz'))


def stub_module(name):
    def analyze(pose,frames,options):
        # A synthetic interval is a contract fixture, NOT an implemented detector.
        boundary=dict(rep_id=1,start_frame=2,end_frame=28,complete=1)
        fields=IDENTITY+('rep_id','example_feature')
        row={k:frames[0][k] for k in IDENTITY}
        row.update(rep_id=1,example_feature=7.)
        def validate(rows):
            if any(r['example_feature'] != 7 for r in rows):
                raise ValueError('Bad fixture feature')
        return ExerciseResult([boundary],{'custom_event_frame':15},[
            Supplement('example_repetitions.csv','repetitions',fields,[row],validate)])
    return SimpleNamespace(NAME=name,analyze=analyze)


@pytest.mark.parametrize('exercise',['sandbag_lunge','burpee_broad_jump'])
def test_other_exercises_use_common_contract_without_squat_events(exercise,tmp_path):
    raw=pose_fixture()
    result=analyze_pose(raw,exercise,module=stub_module(exercise))
    assert result.repetitions[0]['start_frame']==2
    assert result.repetitions[0]['validity']=='unverified'
    assert 'bottom_frame' not in result.exercise_result.boundaries[0]
    output=export_analysis(result,raw,tmp_path)
    assert (output/'example_repetitions.csv').is_file()
    assert not (output/'wall_ball_frames.csv').exists()


@pytest.mark.parametrize('exercise',['sandbag_lunge','burpee_broad_jump'])
def test_planned_exercises_are_not_advertised_as_implemented(exercise):
    with pytest.raises(NotImplementedError,match='not implemented'):
        get_exercise(exercise)


def test_pose_transform_seam_protects_raw_and_records_variant():
    raw=pose_fixture()
    before=raw.landmarks.copy()
    def coordinate_correction(working):
        working.landmarks[:,25,0] += .01
        return working
    result=analyze_pose(raw,'sandbag_lunge',module=stub_module('sandbag_lunge'),
                        pose_transform=coordinate_correction,transform_id='test-coordinate-correction')
    baseline=analyze_pose(raw,'sandbag_lunge',module=stub_module('sandbag_lunge'))
    np.testing.assert_equal(raw.landmarks,before)
    assert result.pose_variant=='test-coordinate-correction'
    assert result.frames[0]['left_knee_deg']!=baseline.frames[0]['left_knee_deg']
    assert result.repetitions[0]['validity']=='unverified'


def test_transform_cannot_change_visibility_or_silently_impute():
    def bad_transform(pose):
        pose.landmarks[:,25,3]=.8
        return pose
    with pytest.raises(ValueError,match='visibility'):
        analyze_pose(pose_fixture(),'sandbag_lunge',module=stub_module('sandbag_lunge'),
                     pose_transform=bad_transform,transform_id='bad')


def test_mismatched_supplement_identity_is_rejected():
    module=stub_module('sandbag_lunge')
    original=module.analyze
    def bad(*args):
        result=original(*args)
        result.supplements[0].rows[0]['video_id']='wrong'
        return result
    module.analyze=bad
    with pytest.raises(ValueError,match='identity'):
        analyze_pose(pose_fixture(),'sandbag_lunge',module=module)


def test_real_pipeline_is_independent_of_archive_and_old_csv(monkeypatch,tmp_path):
    root=Path(__file__).resolve().parents[1]
    paths=list((root/'outputs/pose_cache').glob('pose-*.npz'))
    if not paths:
        pytest.skip('Local raw pose cache not available')
    pose=next((p for p in (load_pose_cache(path) for path in paths)
               if p.metadata.get('source_name')=='wall_ball1.mp4'),None)
    if pose is None:
        pytest.skip('Local Wall Ball cache not available')
    original_open=builtins.open
    original_path_open=Path.open
    def check(file):
        text=str(file).replace('\\','/').lower()
        if '/archive/' in text or '/results/' in text or text.endswith('knee_angles.csv'):
            raise AssertionError('Formal pipeline must not read historical data')
    def guarded_open(file,*args,**kwargs):
        check(file)
        return original_open(file,*args,**kwargs)
    def guarded_path_open(file,*args,**kwargs):
        check(file)
        return original_path_open(file,*args,**kwargs)
    monkeypatch.setattr(builtins,'open',guarded_open)
    monkeypatch.setattr(Path,'open',guarded_path_open)
    result=analyze_pose(pose,'wall_ball')
    assert len(result.repetitions)==3
    assert [b['bottom_frame'] for b in result.exercise_result.events['bottoms']]==[55,110,164]
    assert all(r['validity']=='unverified' for r in result.repetitions)
    output=export_analysis(result,pose,tmp_path)
    assert json.loads((output/'manifest.json').read_text())['pose_variant']=='raw'


def test_cli_rejects_planned_exercise_before_reading_video():
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B',str(root/'src/run_shared_pipeline.py'),
        '--video','nonexistent.mp4','--exercise','sandbag_lunge'],cwd=root,capture_output=True,text=True)
    assert result.returncode==2
    assert 'not implemented' in result.stderr
