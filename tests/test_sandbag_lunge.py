"""Behavioral lunge tests; synthetic signals are not real-video ground truth."""
from pathlib import Path
import json
import numpy as np
import pytest
from hyrox.contracts import Options
from hyrox.exercises import get_exercise
from hyrox.exercises.sandbag_lunge import (
    LungeConfig, segment_signal, extract_frame_features, validate_extras,
)
from hyrox.features import frame_features
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.pose import PoseData


def cycle():
    return np.r_[np.full(10, 170.), np.linspace(170, 95, 20),
                 np.linspace(95, 170, 20), np.full(10, 170.)]


def alternating_pose():
    # Two bilateral flexions with different front-hip geometry, at non-square resolution.
    angles = np.r_[cycle(), cycle()]
    lm = np.full((len(angles), 33, 4), np.nan)
    for i, angle in enumerate(angles):
        front = 0 if i < 60 else 1
        for offset in (0, 1):
            knee = np.array([180.+80*offset, 220.])
            theta = -np.pi/2 + (0.9 if front == offset else -0.1)*(170-angle)/75
            hip_axis = np.array([np.cos(theta), np.sin(theta)])
            ankle_theta = theta+np.radians(angle)
            points = {25+offset: knee, 23+offset: knee+65*hip_axis,
                      27+offset: knee+65*np.array([np.cos(ankle_theta), np.sin(ankle_theta)])}
            points[11+offset] = points[23+offset]+[0,-65]
            for idx, xy in points.items():
                lm[i,idx] = [xy[0]/480, xy[1]/360, 0., 1.]
    return PoseData(lm,np.ones(len(lm),dtype=bool),
        dict(width=480,height=360,fps=30.,decoded_frames=len(lm),source_sha256='b'*64),Path('synthetic.npz'))


def test_registry_and_complete_last_rep_without_next_descent():
    assert get_exercise('sandbag_lunge').NAME == 'sandbag_lunge'
    events = segment_signal(np.r_[cycle(),cycle()],30.)
    assert len(events['boundaries']) == 2
    for rep in events['boundaries']:
        assert rep['start_frame'] < rep['bottom_frame'] < rep['extension_frame'] < rep['end_frame']
    assert events['boundaries'][0]['end_frame'] <= events['boundaries'][1]['start_frame']


def test_partial_edges_and_flat_standing_are_not_complete():
    assert not segment_signal(np.full(90,170.),30.)['boundaries']
    for signal in (cycle()[32:],cycle()[:33]):
        events = segment_signal(signal,30.)
        assert not events['boundaries']
        assert events['exclusions']


def test_unknown_gap_splits_cycles_instead_of_bridging():
    signal = cycle()
    signal[25:40] = np.nan
    events = segment_signal(signal,30.)
    assert not events['boundaries']
    assert events['unavailable_intervals'] == [dict(start_frame=25,end_frame=40,
                                                   reason='bilateral signal unavailable')]


def test_shallow_and_unrecovered_multiple_minima():
    assert not segment_signal(170-(170-cycle())*.2,30.)['boundaries']
    signal = np.r_[np.linspace(170,95,25),np.linspace(95,135,10),
                   np.linspace(135,90,10),np.linspace(90,170,25)]
    events = segment_signal(signal,30.)
    assert not events['boundaries']
    assert any('multiple minima' in r['reason'] for r in events['exclusions'])


def test_bilateral_features_pipeline_export_and_alternating_leading_proxy(tmp_path):
    pose = alternating_pose()
    before = pose.landmarks.copy()
    result = analyze_pose(pose,'sandbag_lunge')
    np.testing.assert_equal(pose.landmarks,before)
    assert len(result.repetitions) == 2
    reps = result.exercise_result.supplements[1].rows
    assert [r['leading_leg'] for r in reps] == ['left','right']
    assert all(r['validity']=='unverified' for r in result.repetitions)
    assert all(r['events_interpolated']==0 for r in reps)
    out = export_analysis(result,pose,tmp_path)
    assert (out/'sandbag_lunge_frames.csv').is_file()
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['exercise_parameters']['detector_version']=='bilateral_knee_v1'


def test_out_of_image_and_missing_leg_not_supplied_by_selected_side():
    pose = alternating_pose()
    pose.landmarks[:,27,1] = 1.2
    frames = frame_features(pose,'sandbag_lunge','run','video')
    extras = extract_frame_features(pose,frames)
    assert all(np.isnan(r['bilateral_knee_deg']) for r in extras)
    assert not analyze_pose(pose,'sandbag_lunge').repetitions


def test_short_gap_flags_and_long_gap_remains_missing():
    pose = alternating_pose()
    pose.landmarks[27:29,25] = np.nan
    frames = frame_features(pose,'sandbag_lunge','run','video')
    extras = extract_frame_features(pose,frames)
    assert extras[27]['left_knee_interpolated']==1
    assert np.isfinite(extras[27]['bilateral_knee_deg'])
    assert analyze_pose(pose,'sandbag_lunge').exercise_result.supplements[1].rows[0]['events_interpolated']==1
    pose.landmarks[24:38,25] = np.nan
    result = analyze_pose(pose,'sandbag_lunge')
    assert len(result.repetitions)==1
    assert result.exercise_result.events['unavailable_intervals']


def test_ambiguous_front_leg_and_strict_supplement_validation():
    pose = alternating_pose()
    # Equal left/right hip angles do not justify choosing or forcing alternation.
    pose.landmarks[:,[12,24,26,28]] = pose.landmarks[:,[11,23,25,27]]
    result = analyze_pose(pose,'sandbag_lunge')
    rows = result.exercise_result.supplements[1].rows
    assert rows and all(r['leading_leg']=='unknown' for r in rows)
    bad = dict(rows[0],left_knee_valid_fraction=1.1)
    with pytest.raises(ValueError,match='bounds'):
        validate_extras([bad],'repetitions')
    with pytest.raises(ValueError,match='order'):
        validate_extras([dict(rows[0],extension_frame=rows[0]['bottom_frame'])],'repetitions')


@pytest.mark.parametrize('kwargs',[dict(smooth_s=0),dict(min_visibility=2),
    dict(max_gap_s=float('nan')),dict(bottom_max_deg=170),dict(min_cycle_s=9)])
def test_config_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        LungeConfig(**kwargs)
