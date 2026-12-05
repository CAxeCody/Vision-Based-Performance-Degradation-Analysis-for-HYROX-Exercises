import numpy as np
import pytest

from review_wall_ball_rise import measure, replay_observation, source_clock


def motion():
    x=np.arange(70)
    rise = np.clip((x-24)/16, 0, 1)
    wrist = np.clip((x-31)/10, 0, 1)
    return {'knee':60+90*rise, 'hip':55+95*rise, 'wrist':.1+.7*wrist}, (4,24,41,65), 8+x/30


def test_marker_tracks_three_frame_delay_and_source_time():
    signals, bounds, times = motion()
    baseline = measure(signals, 30, bounds, times)
    delayed = np.r_[np.full(3, np.nan), signals['wrist'][:-3]]
    result = measure(dict(signals,wrist=delayed), 30, bounds, times)
    assert result['events']['wrist_20']['time_interval_s'] == pytest.approx(
        np.array(baseline['events']['wrist_20']['time_interval_s']) + .1)
    assert result['events']['knee_20'] == baseline['events']['knee_20']
    assert result['events']['wrist_20']['time_interval_s'][0] > 8


def test_separate_wrist_failure_preserves_lower_body_and_reference_failure_preserves_target():
    sig,bounds,pts=motion()
    reference=measure(sig,30,bounds,pts)
    sig['wrist'][31]=np.nan
    incomplete=measure(sig,30,bounds,pts)
    assert incomplete['events']['wrist_20']['reason']=='missing_observations_in_short_phase'
    assert incomplete['events']['knee_20']['frame_interval']
    assert replay_observation(incomplete,reference)['target_replay_s'] is None
    observation=replay_observation(reference,incomplete)
    assert observation['target_replay_s'] and observation['target_minus_reference_s'] is None


def test_flat_and_truncated_rise_are_unresolved():
    sig,bounds,pts=motion()
    sig['wrist'][:]=1
    assert measure(sig,30,bounds,pts)['events']['wrist_20']['frame_interval'] is None
    sig['wrist']=np.maximum(0,np.arange(len(pts))-27)/20
    assert measure(sig,30,bounds,pts)['events']['wrist_20']['reason']=='observation_ends_while_signal_is_still_rising'


def test_window_is_local_and_scales_within_the_observed_excursion():
    sig,bounds,pts=motion()
    original=measure(sig,30,bounds,pts)
    start,stop=original['phase_frame_interval']
    sig={name:val*1.5+4 for name,val in sig.items()}
    for vals in sig.values():
        vals[:start]=-999
        vals[stop:]=999
    assert measure(sig,30,bounds,pts)['wrist_minus_body_s'] == original['wrist_minus_body_s']


def test_source_map_requires_the_right_original_indices(tmp_path):
    path=tmp_path/'clock.npz'
    np.savez(path,source_frames=[10,13],source_pts_s=[1.,1.1])
    source={'video_sha256':'a','source_group_id':'same','source_frame_interval_half_open':[10,12], 'source_pts_map':str(path)}
    with pytest.raises(ValueError,match='indices'):
        source_clock({'source_sha256':'a','source_group_id':'same'},[{'source_map':source}],{'frames':[{},{}], 'fps':10})
