"""Score one reviewer's copy of a Wall Ball coaching sheet against its untouched original."""
import argparse
from collections import Counter
import json
from pathlib import Path

from hyrox.exports import write_json
from hyrox.feedback.io import read_csv
from hyrox.pose import file_hash


RATINGS = ('supported', 'specific', 'actionable', 'unnecessary_correction')
EDITABLE = set(RATINGS) | {'reviewer', 'reviewer_qualification', 'notes'}
ARMS = ('measured_explanation', 'local_visual_suggestion')
FACTUAL = {'measurement', 'observation', 'no_clear_difference', 'conditional_correction'}
UNRATED = {'abstention', 'unavailable', 'detection_error'}
IDENTITY = ('video_id', 'run_id', 'coach_report_id')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_ratings(values):
    counts = Counter(values)
    decisive = counts['yes'] + counts['no']
    return dict(eligible=len(values), unanswered=counts[''], uncertain=counts['uncertain'],
                yes=counts['yes'], no=counts['no'], decisive=decisive,
                decisive_fraction_of_eligible=decisive / len(values) if values else None,
                yes_fraction_of_decisive=counts['yes'] / decisive if decisive else None)


def evaluate(template, returned):
    required = {*IDENTITY, 'rep_id', 'reference_rep_id', 'condition', 'feedback_type', 'evidence_source',
                'correction_offered', 'action', 'observation', *EDITABLE}
    require(template and all(required <= row.keys() for row in template),
            'Supply the original report sheet with evidence and correction applicability fields.')
    identity = {k: template[0][k] for k in IDENTITY}
    expected = {}
    for row in template:
        key = (row['rep_id'], row['condition'])
        require(all(row[k] == v and v for k, v in identity.items())
                and key not in expected and key[1] in ARMS, 'Mixed or duplicate report opportunities')
        kind = row['feedback_type']
        offered = kind == 'conditional_correction'
        require(kind in FACTUAL | UNRATED and row['correction_offered'] == str(offered)
                and bool(row['action']) == offered, 'Inconsistent correction provenance')
        for field in RATINGS:
            applicable = kind in FACTUAL if field in ('supported', 'specific') else offered
            require(row[field] == ('' if applicable else 'not_applicable'),
                    'Use an unedited template with the original applicability values.')
        require(not any(row[f].strip() for f in ('reviewer', 'reviewer_qualification', 'notes')),
                'Use an unedited original template.')
        expected[key] = row
    for rep in {key[0] for key in expected}:
        require(all((rep, arm) in expected for arm in ARMS) and
                len({expected[rep, arm]['reference_rep_id'] for arm in ARMS}) == 1,
                'Both arms must have the same target and reference.')

    votes, reviewers, experience = {}, {}, set()
    for row in returned:
        key = (row.get('rep_id'), row.get('condition'))
        require(key in expected and key not in votes, 'Unknown or repeated target/arm')
        original = expected[key]
        require(row.keys() == original.keys() and all(row[k] == original[k] for k in original.keys() - EDITABLE),
                'A frozen field differs from the athlete report.')
        entry = {}
        for field in RATINGS:
            raw = row[field]
            require(isinstance(raw, str), 'Incomplete rating row')
            value = raw.strip().lower()
            if original[field] == 'not_applicable':
                require(value in ('', 'not_applicable'), 'Rating supplied for an inapplicable field')
            else:
                require(value in ('', 'yes', 'no', 'uncertain'), 'Expected yes, no, uncertain or blank')
                entry[field] = value
        votes[key] = entry
        if any(entry.values()):
            reviewer = (row['reviewer'] or '').strip()
            require(reviewer, 'Attribute each rated row to its reviewer.')
            reviewers[reviewer.casefold()] = reviewer
            role = (row['reviewer_qualification'] or '').strip()
            if role:
                experience.add(role)
    require(len(reviewers) <= 1, 'Use one export per reviewer.')

    results = {}
    for arm in ARMS:
        keys = [k for k in expected if k[1] == arm]
        cues = [k for k in keys if expected[k]['correction_offered'] == 'True']
        def ratings(field, group):
            return summarize_ratings([votes.get(k, {}).get(field, '') for k in group if expected[k][field] == ''])
        results[arm] = dict(selected=len(keys), feedback_types=dict(Counter(expected[k]['feedback_type'] for k in keys)),
                            corrections_offered=len(cues), correction_fraction_of_selected=len(cues) / len(keys),
                            ratings={field:ratings(field, keys) for field in RATINGS},
                            supported_corrections=ratings('supported', cues))
    return dict(**identity, reviewer=next(iter(reviewers.values()), None),
                self_reported_experience=sorted(experience), rated_rows=sum(bool(any(v.values())) for v in votes.values()),
                by_planned_arm=results, coaching_benefit=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('template', type=Path, help='Unedited coaching_review_blank.csv from the athlete report')
    parser.add_argument('--review', type=Path, help='One attributed, optionally partial, returned CSV')
    parser.add_argument('--output', type=Path, help='Exclusive output JSON. Without this option, print the summary.')
    args = parser.parse_args()
    result = evaluate(read_csv(args.template), read_csv(args.review) if args.review else [])
    result['template_sha256'] = file_hash(args.template)
    result['return_sha256'] = file_hash(args.review) if args.review else None
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
