"""Compare independent rise annotations and frozen visual/pose landmarks on the original video clock."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from statistics import mean
from uuid import uuid4

import numpy as np

from hyrox.aqa.event_review import case_fingerprint
from hyrox.exports import write_json
from hyrox.feedback.io import read_json
from hyrox.pose import file_hash


EVENTS = ('rise_onset', 'arm_rise')
STATUSES = ('observed', 'uncertain', 'not_visible', 'unlabeled')
PROXIES = {
    'rise_onset': ('knee_20', 'hip_20'),
    'arm_rise': ('wrist_20', 'hands_above_head_sparse', 'hands_above_head_dense'),
}


def discrepancy(first, second):
    difference = (sum(first) - sum(second)) / 2.
    return dict(signed_midpoint_s=difference, abs_midpoint_s=abs(difference),
                interval_gap_s=max(0., first[0] - second[1], second[0] - first[1]),
                first_width_s=first[1] - first[0], second_width_s=second[1] - second[0])


def summarize(scores):
    kept = [s for s in scores if s is not None]
    return dict(opportunities=len(scores), paired=len(kept),
                coverage=len(kept)/len(scores) if scores else None,
                **{k:mean(row[k] for row in kept) if kept else None for k in
                   ('signed_midpoint_s', 'abs_midpoint_s', 'interval_gap_s', 'first_width_s', 'second_width_s')})


def read_rater(rows, cases, manifest_sha):
    """Keep each reviewer separate. An uncertain or exposed label cannot become an observed event."""
    if not isinstance(rows, list):
        raise ValueError('Expected an exported annotation list')
    names = set()
    results, seen, excluded = {}, set(), []
    for row in rows:
        cid = row['case_id']
        if cid in seen or cid not in cases:
            raise ValueError('Duplicate or unknown review case')
        seen.add(cid)
        case = cases[cid]
        if row.get('review_packet_id') != case['packet_id'] or any(row.get(k) != v for k,v in case['identity'].items()):
            raise ValueError('Annotation identity differs from frozen case, source, role or rep')
        if set(row['events']) != set(EVENTS):
            raise ValueError('Unexpected event fields')
        name = row['reviewer'].strip()
        if name:
            names.add(name)
        statuses = {e: value['status'] for e,value in row['events'].items()}
        if any(status not in STATUSES for status in statuses.values()):
            raise ValueError('Invalid review status')
        if row.get('provenance') == 'unlabeled' and all(v == 'unlabeled' for v in statuses.values()):
            if any(item['frame_interval'] is not None for item in row['events'].values()):
                raise ValueError('Unlabeled row has interval')
            continue
        if row.get('manifest_digest') != manifest_sha:
            raise ValueError('Review belongs to another packet')
        if not name or row.get('provenance') != 'human_visual_annotation' or row.get('predictions_seen') is not False:
            excluded.append(cid)
            continue
        for event, value in row['events'].items():
            status, interval = value['status'], value['frame_interval']
            if status == 'observed':
                if (not isinstance(interval, list) or len(interval) != 2 or
                    any(type(f) is not int for f in interval) or
                    not case['start'] <= interval[0] <= interval[1] < case['end']):
                    raise ValueError('Observed frame bracket is unordered or outside the displayed excerpt')
                times = [float(case['pts'][f]) for f in interval]
            elif interval is not None:
                raise ValueError('Unresolved event has frame endpoints')
            else:
                times = None
            results[cid,event] = dict(status=status, time_s=times, clip_frames=interval)
    if len(names) > 1:
        raise ValueError('Each input file must belong to a single reviewer')
    return next(iter(names), ''), results, excluded


def compare_raters(first, second):
    """Denominator is the common reviewed subset. Missing annotations never count as agreement."""
    by_event = {}
    for event in EVENTS:
        keys = sorted(k for k in first.keys() & second.keys() if k[1] == event and
                      first[k]['status'] != 'unlabeled' and second[k]['status'] != 'unlabeled')
        pairs, timings = Counter(), []
        for key in keys:
            a,b = first[key], second[key]
            pairs[a['status']+'/'+b['status']] += 1
            timings.append(discrepancy(a['time_s'], b['time_s']) if a['time_s'] and b['time_s'] else None)
        by_event[event] = dict(reviewed_by_both=len(keys), status_pairs=dict(pairs),
            matching_status=sum(first[k]['status'] == second[k]['status'] for k in keys),
            intervals=summarize(timings), cases=[k[0] for k in keys])
    return by_event


def read_frozen(packet, receipt):
    spec = read_json(packet)
    paths = read_json(receipt)
    prepared = Path(spec['prepared_dir'])
    if Path(paths['prepared_dir']).resolve() != prepared.resolve():
        raise ValueError('Comparison and annotation packet belong to different runs')
    comparison = Path(paths['comparison_dir'])/'comparison.json'
    kinematic = receipt.parent/'kinematic/rise_sequence.json'
    files = {comparison:paths['comparison_sha256'], kinematic:paths['kinematic_sha256'],
             prepared/'cases.json':spec['case_set_sha256']}
    if any(file_hash(p) != digest for p,digest in files.items()):
        raise ValueError('Frozen input integrity check failed')
    raw, vision, pose = (read_json(p) for p in (prepared/'cases.json',comparison,kinematic))
    if any(r['cases_sha256'] != spec['case_set_sha256'] for r in (vision,pose)):
        raise ValueError('Model outputs have different frozen cases')
    lookup = {(c['case_id'],c['media']['density']):c for c in raw}
    index, estimates = {}, {}
    for entry in spec['cases']:
        cid = entry['case_id']
        case = lookup[cid,'dense']
        media, source = case['media'], case['source_map']
        rid = media['rep_id']
        identity = dict(case_id=cid, rep_id=rid, role='target', source_group_id=case['source_group_id'],
                        source_sha256=media['source_sha256'], original_sha256=source['source_sha256'],
                        case_fingerprint=case_fingerprint(case), source_pts_sha256=source['source_pts_sha256'])
        window = media['windows']['target']
        if cid in index or any(entry[k] != v for k,v in identity.items()) or entry['window'] != window:
            raise ValueError('Packet no longer matches its frozen cases')
        if file_hash(source['source_pts_map']) != source['source_pts_sha256']:
            raise ValueError('Source presentation time map changed')
        with np.load(source['source_pts_map'], allow_pickle=False) as mapping:
            pts = mapping['source_pts_s'].copy()
        index[cid] = dict(identity=identity, packet_id=spec['packet_id'], pts=pts,
                          start=window['start_frame'], end=window['end_frame'])
        events = pose['reps'][str(rid)].get('events', {})
        estimates[cid] = {name:events.get(name,{}).get('time_interval_s') for name in ('knee_20','hip_20','wrist_20')}
        for density in ('sparse', 'dense'):
            pred, = [p for p in vision['results']['events_'+density] if p['case_id'] == cid]
            if pred['case_fingerprint'] != case_fingerprint(lookup[cid,density]):
                raise ValueError('Frame-state evidence belongs to another case')
            checked = pred.get('checked', {})
            hand = checked.get('roles', {}).get('target', {}).get('events', {}).get('arm_rise', {})
            frames = hand.get('frame_interval') if checked.get('accepted') else None
            estimates[cid]['hands_above_head_'+density] = [float(pts[f]) for f in frames] if frames else None
    return index, estimates


def evaluate(packet, receipt, annotation_files):
    index, estimates = read_frozen(packet, receipt)
    digest = file_hash(packet)
    reviews, raters, human_events = [], {}, set()
    for path in annotation_files:
        name, observed, excluded = read_rater(read_json(path), index, digest)
        if name:
            if name in raters:
                raise ValueError('Same reviewer supplied twice')
            raters[name] = observed
        record = dict(reviewer=name or None, annotation_sha256=file_hash(path), excluded_cases=excluded,
                      label_statuses=dict(Counter(v['status'] for v in observed.values())),
                      events=[], proxies={}, common_by_event={})
        for event,names in PROXIES.items():
            rows = [(cid,val) for (cid,e),val in observed.items() if e == event and val['status']=='observed']
            common = [cid for cid,_ in rows if all(estimates[cid][proxy] is not None for proxy in names)]
            record['common_by_event'][event] = dict(case_ids=common, n=len(common), proxies={})
            for proxy in names:
                scores, paired = [], []
                for cid,val in rows:
                    estimate = estimates[cid][proxy]
                    score = discrepancy(estimate,val['time_s']) if estimate is not None else None
                    human_events.add((cid,event))
                    scores.append(score)
                    if cid in common:
                        paired.append(score)
                    record['events'].append(dict(case_id=cid,event=event,proxy=proxy,human_pts_s=val['time_s'],
                        human_clip_frames=val['clip_frames'],proxy_pts_s=estimate,comparison=score))
                record['proxies'][proxy] = summarize(scores)
                record['common_by_event'][event]['proxies'][proxy] = summarize(paired)
        reviews.append(record)
    return dict(distinct_human_observed_case_events=len(human_events), reviews=reviews,
                agreement=[dict(reviewers=[a,b],events=compare_raters(raters[a],raters[b])) for a,b in combinations(raters,2)],
                status='human_intervals_available' if human_events else 'awaiting_independent_event_intervals',
                manifest_sha256=digest, receipt_sha256=file_hash(receipt),
                definitions='Comparisons measure signed timing differences from human motion onset. Pose progress and hands-above-head crossings are later posture landmarks. All times use the original source PTS.',
                correction_precision=None, coaching_benefit=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--frozen-result', required=True, type=Path)
    parser.add_argument('--annotations', action='append', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.manifest, args.frozen_result, args.annotations)
    out = args.output_root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    out.mkdir(parents=True)
    write_json(out/'evaluation.json', report)
    print(f"{report['status']} — {report['distinct_human_observed_case_events']} events — {out}")


if __name__ == '__main__':
    main()
