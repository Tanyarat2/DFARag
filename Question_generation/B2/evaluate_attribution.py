"""Offline attribution scoring. Human decisions are read here only, never by B2."""
import argparse
import hashlib
import json
from pathlib import Path

from .json_io import write_json as _write_json

ANNOTATORS = ('KH', 'PS', 'WN')
STAGES = {'Retrieval': tuple(f'E{i}' for i in range(4, 7)),
          'Reranking': ('E7', 'E8'), 'Generation': tuple(f'E{i}' for i in range(9, 17))}
ALL_CODES = {f'E{i}' for i in range(1, 17)}


def load_annotations(root):
    profiles, hashes = {a: {} for a in ANNOTATORS}, {}
    for path in sorted(Path(root).rglob('annotations_*.json')):
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(rows, list):
            raise ValueError(f'Expected annotation array: {path}')
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in rows:
            annotator = row.get('annotator')
            if annotator not in profiles:
                continue
            method = str(row.get('method') or path.parent.name).casefold()
            key = (method, str(row['id']), int(row['turn']))
            labels = row.get('failure_types') or ([row['failure_type']] if row.get('failure_type') else [])
            if not isinstance(labels, list) or any(not isinstance(c, str) for c in labels):
                raise ValueError('Annotation failure_types must be an array of strings')
            codes = set(labels)
            eligible = (row.get('review_complete') is True and
                        (bool(codes & ALL_CODES) or 'not_a_failure' in codes or row.get('human_label') == 'correct') and
                        not codes - ALL_CODES - {'not_a_failure'} and
                        not (codes & ALL_CODES and ('not_a_failure' in codes or row.get('human_label') == 'correct')) and
                        row.get('failure_taxonomy') == 'ragec-e1-e16-2026')
            value = {'eligible': eligible, 'labels': sorted(codes & ALL_CODES)}
            if key in profiles[annotator] and profiles[annotator][key] != value:
                raise ValueError(f'Conflicting duplicate annotation for {annotator}: {key}')
            profiles[annotator][key] = value
    if not hashes:
        raise ValueError('No annotations_*.json files found')
    return profiles, hashes


def scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1,
            'more_than_half_recovered': recall > .5 if recall is not None else None,
            'precision_and_recall_above_half': (precision is not None and precision > .5 and recall > .5)
                if recall is not None else None}


def evaluate(records, profiles, *, reference='majority', scope='original-only'):
    if reference not in ('majority', *ANNOTATORS) or scope not in ('original-only', 'saved-record-proxy'):
        raise ValueError('Invalid reference or scope policy')
    rows, skipped, seen = [], [], set()
    for record in records:
        method = str(record.get('source_method') or record['query_id'].split(':', 1)[0]).casefold()
        key = (method, str(record['conversation_id']), int(record['original_turn']))
        if key in seen:
            raise ValueError(f'Duplicate result turn: {key}')
        seen.add(key)
        decisions = {a: profiles[a].get(key) for a in ANNOTATORS}
        reason = ('Incomplete run or absent attribution' if record.get('status') != 'complete' or not record.get('final_attribution')
                  else 'Missing/ineligible annotation or incompatible rubric' if any(not d or not d['eligible'] for d in decisions.values()) else None)
        if reason:
            skipped.append({'query_id': record['query_id'], 'reason': reason})
            continue
        gold = ({c for c in ALL_CODES if sum(c in d['labels'] for d in decisions.values()) >= 2}
                if reference == 'majority' else set(decisions[reference]['labels']))
        final = record['final_attribution']
        prediction, excluded = set(), []
        for code in final.get('supported_failures', []):
            execution = final.get('label_scopes', {}).get(code) or (
                record.get('failure_type_coverage', {}).get(code, {}).get('execution'))
            if execution and execution != 'original_saved_records' and scope == 'original-only':
                excluded.append({'code': code, 'execution': execution})
            else:
                prediction.add(code)
        stages = {}
        for stage, codes in STAGES.items():
            truth, predicted = gold & set(codes), prediction & set(codes)
            excluded_codes = {v['code'] for v in excluded}
            unknown = [c for c in codes if c in excluded_codes or
                       record.get('failure_type_coverage', {}).get(c, {}).get('result') in {'unknown', 'pending'}]
            stages[stage] = {'reference': sorted(truth, key=lambda c: int(c[1:])),
                'predicted': sorted(predicted, key=lambda c: int(c[1:])),
                'missed': sorted(truth - predicted, key=lambda c: int(c[1:])),
                'extra': sorted(predicted - truth, key=lambda c: int(c[1:])),
                'unknown_codes': unknown, 'exact_match': truth == predicted,
                **scores(len(truth & predicted), len(predicted - truth), len(truth - predicted))}
        rows.append({'query_id': record['query_id'], 'conversation_number': record.get('conversation_number'),
            'excluded_nonoriginal_predictions': excluded, 'stages': stages})
    aggregate = {}
    for stage, codes in STAGES.items():
        values = [r['stages'][stage] for r in rows]
        aggregate[stage] = {**scores(*(sum(v[k] for v in values) for k in ('tp', 'fp', 'fn'))),
            'turns': len(values), 'exact_match_rate': sum(v['exact_match'] for v in values) / len(values) if values else None,
            'unknown_rate': sum(len(v['unknown_codes']) for v in values) / (len(values) * len(codes)) if values else None,
            'reference_positive_labels': sum(len(v['reference']) for v in values),
            'per_code': {c: scores(sum(c in v['reference'] and c in v['predicted'] for v in values),
                                   sum(c not in v['reference'] and c in v['predicted'] for v in values),
                                   sum(c in v['reference'] and c not in v['predicted'] for v in values)) for c in codes}}
    return {'reference_policy': reference, 'scope_policy': scope, 'stages': aggregate,
            'matched_turns': len(rows), 'skipped_turns': skipped, 'rows': rows,
            'interpretation': ('Later-experiment positives excluded; predictions compared with original-turn annotations.'
                if scope == 'original-only' else
                'Exploratory proxy only: later execution predictions compared with original-turn annotations; NOT same-execution accuracy.'),
            'target': 'Recover >50% of human positive labels per stage; also require precision >50% to avoid label spamming.',
            'unknown_policy': 'Unknowns are not predictions; a human-positive unknown counts as a missed label. No unknowns are silently dropped.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--annotations-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', choices=('majority', *ANNOTATORS), default='majority')
    parser.add_argument('--scope', choices=('original-only', 'saved-record-proxy'), default='original-only')
    parser.add_argument('--evaluation-role', choices=('development', 'held-out'), default='development')
    args = parser.parse_args()
    source = args.run_dir / 'diagnostic_results.json'
    if args.run_dir.resolve() == args.output.parent.resolve() or args.run_dir.resolve() in args.output.resolve().parents:
        parser.error('Store offline annotation evaluation OUTSIDE the model run directory')
    profiles, hashes = load_annotations(args.annotations_dir)
    report = evaluate(json.loads(source.read_text(encoding='utf-8')), profiles, reference=args.reference, scope=args.scope)
    report.update(evaluation_role=args.evaluation_role,
        split_note='Development conversations used for debugging are not held-out evidence; role is declared by the caller.',
        annotation_file_hashes=hashes, run_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        annotator_scores={a: evaluate(json.loads(source.read_text(encoding='utf-8')), profiles, reference=a,
                                    scope=args.scope)['stages'] for a in ANNOTATORS})
    _write_json(args.output, report)
    for stage, value in report['stages'].items():
        display = lambda x: 'N/A' if x is None else f'{100*x:.1f}%'
        print(f'{stage}: recall={display(value["recall"])}; precision={display(value["precision"])}; '
              f'F1={display(value["f1"])}; human positives={value["reference_positive_labels"]}')
    print(f'Matched {report["matched_turns"]} turns; {args.evaluation_role}; {args.scope}. Open {args.output}')


if __name__ == '__main__':
    main()
