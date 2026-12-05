"""Locate lower-body extension and shoulder-relative wrist lift in a prepared Wall Ball review."""
import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from hyrox.aqa.event_review import interval_difference
from hyrox.exports import write_json
from hyrox.feedback.io import assert_unchanged, load_run, read_json
from hyrox.feedback.wall_ball import Config, signals_for_side
from hyrox.pose import file_hash
from hyrox.signals import smooth_finite_runs


SMOOTH_SECONDS = (.17, .23, .33)
EARLY_FRACTION = .20
LATE_FRACTION = .80


def _crossing(smoothed, anchor, fraction, floor_range, sustain, earliest):
    """Locate a unique sustained upward crossing within the reviewed part of one cycle."""
    # Savitzky-Golay roundoff can make numerically equal plateau frames look distinct.
    # Use the first tied maximum and resolve equality consistently at a crossing.
    tolerance = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(smoothed))))
    post = smoothed[anchor:]
    high_index = anchor + int(np.flatnonzero(post >= post.max() - tolerance)[0])
    low = float(np.quantile(smoothed[:high_index + 1], .10))
    high = float(np.quantile(smoothed[anchor:], .90))
    span = high - low
    if span < floor_range:
        return None, 'insufficient_observed_excursion'
    if high_index >= len(smoothed) - 2 and smoothed[-1] - smoothed[-3] > .035 * span:
        return None, 'observation_ends_while_signal_is_still_rising'
    threshold = low + fraction * span
    above = smoothed >= threshold - tolerance
    candidates = [
        i for i in range(max(sustain, earliest), min(high_index + 1, len(above) - sustain + 1))
        if not above[i - sustain:i].any() and above[i:i + sustain].all()
    ]
    if len(candidates) != 1:
        return None, 'ambiguous_repeated_crossing' if candidates else 'no_supported_upward_crossing'
    return candidates[0], None


def milestone(signal, start, stop, bottom, fps, fraction, minimum_range, *, body_signal=False):
    """Enclose timings across three smoothing choices. Missing samples give an explicit abstention."""
    values = np.asarray(signal[start:stop], dtype=float)
    coverage = float(np.isfinite(values).mean()) if len(values) else 0.
    result = dict(frame_interval=None, fraction=fraction, coverage=coverage)
    sustain = max(2, round(.08 * fps))
    if len(values) < 2 * sustain + 3:
        return dict(result, reason='too_few_phase_frames')
    if coverage < 1:
        return dict(result, reason='missing_observations_in_short_phase')
    anchor = bottom - start
    frames = []
    for seconds in SMOOTH_SECONDS:
        smoothed = smooth_finite_runs(values, fps, seconds)
        crossing, reason = _crossing(smoothed, anchor, fraction, minimum_range, sustain,
                                     max(0, anchor - 1) if body_signal else 0)
        if crossing is None:
            return dict(result, reason=reason)
        frames.append(start + crossing)
    if max(frames) - min(frames) > 2:
        return dict(result, reason='smoothing_choices_differ_by_more_than_two_frames',
                    crossing_frames=frames)
    return dict(result, frame_interval=[min(frames) - 1, max(frames)],
                crossing_frames=frames, reason='sustained_crossing')


def measure(signals, fps, bounds, pts):
    """Return replay locations on a source clock and signed separations of observable milestones."""
    start, bottom, extension, end = bounds
    if not 0 <= start < bottom < extension < end <= len(pts):
        raise ValueError('Invalid rep or phase bounds')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be positive')
    if any(len(signals[name]) != len(pts) for name in ('knee', 'hip', 'wrist')):
        raise ValueError('Signals and frame timestamps must have the same length')
    lo = max(start, bottom - round(.23 * fps))
    hi = min(end, extension + round(Config().post_extension_s * fps) + 1)
    clock = np.asarray(pts[lo:hi], dtype=float)
    if not np.isfinite(clock).all() or not np.all(np.diff(clock) > 0):
        raise ValueError('Non-monotonic or missing source timestamps')
    events = {}
    for channel, minimum in [('knee', 15.), ('hip', 15.), ('wrist', Config().min_wrist_range_torso)]:
        fractions = (EARLY_FRACTION,) if channel == 'wrist' else (EARLY_FRACTION, LATE_FRACTION)
        for fraction in fractions:
            event = milestone(signals[channel], lo, hi, bottom, fps, fraction, minimum,
                              body_signal=channel != 'wrist')
            frames = event['frame_interval']
            event['time_interval_s'] = [float(pts[f]) for f in frames] if frames else None
            events[f'{channel}_{int(100 * fraction)}'] = event
    wrist = events['wrist_20']['time_interval_s']
    gaps = {
        name: interval_difference(wrist, events[name]['time_interval_s'])
        for name in ('knee_20', 'hip_20', 'knee_80', 'hip_80')
    }
    return dict(phase_frame_interval=[lo, hi], events=events, wrist_minus_body_s=gaps)


def source_clock(prepared, cases, run):
    """Verify identity and link each clip frame to its absolute source presentation time."""
    total = len(run['frames'])
    source = cases[0].get('source_map')
    if any(case.get('source_map') != source for case in cases):
        raise ValueError('Prepared cases mix source mappings')
    if source is None:
        return np.asarray([float(row['timestamp_s']) for row in run['frames']]), 0, 'exported_clip_CFR'
    if source['video_sha256'] != prepared['source_sha256'] or source['source_group_id'] != prepared['source_group_id']:
        raise ValueError('Clip mapping belongs to another source')
    first, last = source['source_frame_interval_half_open']
    if last - first != total:
        raise ValueError('Source mapping has a different frame count')
    if source.get('source_pts_sha256') and file_hash(source['source_pts_map']) != source['source_pts_sha256']:
        raise ValueError('Source timing map changed')
    with np.load(source['source_pts_map'], allow_pickle=False) as mapping:
        if not np.array_equal(mapping['source_frames'], np.arange(first, last)):
            raise ValueError('Source frame indices are not aligned')
        times = mapping['source_pts_s'].copy()
    if times.shape != (total,) or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Invalid original source PTS')
    if abs(times[0] - first / run['fps']) > 1.5 / run['fps'] or not np.allclose(np.diff(times), 1 / run['fps'], rtol=0, atol=.002):
        raise ValueError('Source PTS do not correspond to this CFR clip')
    return times, first, 'original_source_PTS'


def replay_observation(target, reference):
    """Separate what a person can replay in one cycle from a target/reference difference."""
    arm = target.get('events', {}).get('wrist_20', {})
    knee = target.get('events', {}).get('knee_80', {})
    if not arm.get('time_interval_s') or not knee.get('time_interval_s'):
        return dict(status='insufficient_evidence', text='The wrist and knee timing comparison is unavailable for this squat.',
                    target_replay_s=None, target_minus_reference_s=None)
    a, b = arm['time_interval_s']
    lo, hi = target['wrist_minus_body_s']['knee_80']
    if lo > 0:
        relation = f'the wrist crossed its early lift marker {lo:.2f}–{hi:.2f} s after the knee crossed its late extension marker'
    elif hi < 0:
        relation = f'the wrist crossed its early lift marker {abs(hi):.2f}–{abs(lo):.2f} s before the knee crossed its late extension marker'
    else:
        relation = 'the timing intervals for early wrist lift and late knee extension overlap'
    reference_gap = reference.get('wrist_minus_body_s', {}).get('knee_80') if reference else None
    delta = interval_difference([lo, hi], reference_gap)
    return dict(status='replay_available', text=f'Replay {a:.2f}–{b:.2f} s. In this squat, {relation}.',
                target_replay_s=[a,b], target_minus_reference_s=delta)


def analyze_prepared(directory):
    directory = Path(directory).resolve()
    prepared = read_json(directory/'prepared.json')
    cases_path = directory/'cases.json'
    if file_hash(cases_path) != prepared['cases_sha256']:
        raise ValueError('Frozen case definitions have changed')
    if file_hash(prepared['review_config']) != prepared['review_config_sha256']:
        raise ValueError('Source review changed after cases were prepared')
    cases = [case for case in read_json(cases_path) if case['media']['density'] == 'dense']
    if not cases:
        raise ValueError('No prepared target cases')
    run = load_run(prepared['analysis_dir'])
    if run['hashes'] != prepared['input_sha256'] or run['manifest']['raw_pose_metadata']['source_sha256'] != prepared['source_sha256']:
        raise ValueError('Shared analysis does not match the frozen cases')
    config = read_json(prepared['review_config'])
    if config['video_sha256'] != prepared['source_sha256'] or config['run_id'] != run['manifest']['run_id']:
        raise ValueError('View review is from another run')
    side = run['frames'][0]['selected_side']
    signals = signals_for_side(run, side, Config())
    pts, offset, clock_kind = source_clock(prepared, cases, run)
    indexed = {int(r['rep_id']): r for r in run['reps']}
    exclusions = {r['rep_id']: r['reason'] for r in config.get('exclusions', [])}
    measured = {}
    output = []
    for case in cases:
        plan = case['plan']
        for rid in (plan['rep_id'], plan['reference_rep_id']):
            if rid in measured:
                continue
            row, extra = indexed[rid], run['rep_extras'][rid]
            bounds = [int(row['start_frame']), int(extra['bottom_frame']), int(extra['extension_frame']), int(row['end_frame'])]
            if not config['view_reviewed'] or rid in exclusions or not int(row['complete']) or int(extra['events_interpolated']):
                measured[rid] = dict(status='withheld', reason=exclusions.get(rid, 'view_or_event_support_incomplete'))
            else:
                measured[rid] = measure(signals, run['fps'], bounds, pts)
                measured[rid]['bounds'] = bounds
        tid, ref = plan['rep_id'], plan['reference_rep_id']
        observation = replay_observation(measured[tid], measured[ref])
        frames = measured[tid].get('events', {}).get('wrist_20', {}).get('frame_interval')
        stills = [case['media']['review_frames'][str(f)]['path'] for f in frames] if frames else []
        output.append(dict(case_id=case['case_id'],target_rep_id=tid,reference_rep_id=ref,
                           observation=observation, wrist_marker_images=stills))
    assert_unchanged(run)
    return dict(version='rise_sequence_milestones_v1', prepared_dir=str(directory), source_group_id=prepared['source_group_id'],
                split=prepared['split'], cases_sha256=prepared['cases_sha256'], shared_input_sha256=run['hashes'],
                source_map_sha256=file_hash(cases[0]['source_map']['source_pts_map']) if cases[0].get('source_map') else None,
                timestamp_basis=clock_kind, source_frame_offset=offset, selected_side=side, fps=run['fps'],
                source_video=cases[0]['source_map']['source_file'] if cases[0].get('source_map') else prepared['video'],
                progress_definition='20% or 80% of the local rise between the 10th percentile before the observed high point and the 90th percentile after the shared bottom.',
                visibility_floor=Config().min_visibility, smoothing_seconds=SMOOTH_SECONDS,
                reps=measured, cases=output, quality_score=None, action=None)


def render(directory, result):
    table = []
    for case in result['cases']:
        obs = case['observation']
        delta = obs['target_minus_reference_s']
        comparison = f'{delta[0]:+.2f} to {delta[1]:+.2f} s' if delta else 'Unavailable'
        links = ''
        if obs['target_replay_s']:
            a,b = obs['target_replay_s']
            replay = Path(result['source_video']).resolve().as_uri() + f'#t={max(0,a-.55):.3f},{b+.45:.3f}'
            links = f' <a href="{html.escape(replay, quote=True)}">Play the rise</a>'
            for title, path in zip(('First frame', 'Last frame'), case['wrist_marker_images']):
                links += f' · <a href="{html.escape(Path(path).resolve().as_uri(), quote=True)}">{title}</a>'
        table.append(f'<tr><td>{case["target_rep_id"]}</td><td>{case["reference_rep_id"]}</td>'
                     f'<td>{html.escape(obs["text"])}{links}</td><td>{comparison}</td></tr>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball rise review</title>'
            '<style>body{margin:3rem auto;max-width:960px;padding:0 1rem;font:17px/1.6 system-ui;color:#182c3d}'
            'table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ccd6dd;text-align:left}</style>'
            '<h1>Wall Ball rise review</h1><p>Each replay locates the wrist reaching 20% of its shoulder-relative rise '
            'and the knee reaching 80% of its projected extension. The last column compares their signed time '
            'separation across two repetitions of the same athlete.</p>'
            f'<p>Clock: {html.escape(result["timestamp_basis"])}. Event times include sampling and smoothing uncertainty.</p>'
            '<table><tr><th>Rep</th><th>Reference rep</th><th>Replay observation</th><th>Change vs. reference</th></tr>'
            + ''.join(table) + '</table><p>Assessing the start of arm drive or a technique correction requires '
            'review of the source motion. A deliberate rest can change the timing.</p><a href="rise_sequence.json">Measurements</a></html>')
    with (directory/'index.html').open('x',encoding='utf8') as f:
        f.write(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=Path('outputs/wall_ball_rise_review'))
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    prepared_dir = args.prepared_dir.resolve()
    analysis_dir = Path(read_json(prepared_dir/'prepared.json')['analysis_dir']).resolve()
    if output_root.is_relative_to(prepared_dir) or output_root.is_relative_to(analysis_dir):
        raise ValueError('Choose an output directory outside the frozen inputs')
    result = analyze_prepared(prepared_dir)
    output = output_root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    output.mkdir(parents=True)
    write_json(output/'rise_sequence.json', result)
    render(output, result)
    print(output)


if __name__ == '__main__':
    main()
