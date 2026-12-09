"""Report gold agreement (Micro/Macro-F1, per-label, and optional B0 vs B2 diff)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .json_io import write_json as _write_json
from .mesec_adapter import predicted_labels
from failure_classification.errorclassification.evidence.assessment import pipeline_diagnostics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _gold_for_entry(annotations, entry):
    votes, reviewers = Counter(), set()
    method = entry['source_method']
    for path in (annotations / method).glob(f'annotations_{method}_*.json'):
        for record in read(path):
            if record.get('id') == entry['conversation_id'] and str(record.get('turn')) == str(entry['original_turn']):
                reviewer = record.get('annotator') or path.stem
                if reviewer not in reviewers:
                    reviewers.add(reviewer)
                    votes.update(set(record.get('failure_types') or []))
    return {code for code, count in votes.items() if count >= 2 and count > len(reviewers) / 2}


def _score_counts(totals):
    tp = sum(c['tp'] for c in totals.values())
    fp = sum(c['fp'] for c in totals.values())
    fn = sum(c['fn'] for c in totals.values())
    micro_p = tp / (tp + fp) if (tp + fp) else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0
    per_code_f1 = []
    for c in totals.values():
        if c['tp'] + c['fn'] == 0 and c['fp'] == 0:
            continue
        p = c['tp'] / (c['tp'] + c['fp']) if (c['tp'] + c['fp']) else 0.0
        r = c['tp'] / (c['tp'] + c['fn']) if (c['tp'] + c['fn']) else 0.0
        per_code_f1.append((2 * p * r / (p + r)) if (p + r) else 0.0)
    macro_f1 = sum(per_code_f1) / len(per_code_f1) if per_code_f1 else 0.0
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'micro_precision': round(micro_p, 4),
        'micro_recall': round(micro_r, 4),
        'micro_f1': round(micro_f1, 4),
        'macro_f1_present_labels': round(macro_f1, 4),
    }


def _evaluate_result_file(folder, annotations, filename):
    rows = []
    totals = {f'E{i}': Counter() for i in range(1, 17)}
    for index, entry in enumerate(read(folder / 'selection.json')['selection'], 1):
        case_dir = folder / 'cases' / f'case_{index:03d}'
        result_path = case_dir / filename
        if not result_path.exists():
            continue
        case = read(case_dir / 'classification_input.json')
        saved = read(result_path)
        prediction = saved['prediction']
        gold = _gold_for_entry(annotations, entry)
        gold_e = {code for code in gold if code.startswith('E')}
        predicted = predicted_labels(prediction)
        engine = saved.get('engine') or prediction.get('classifier_engine') or 'legacy'
        if engine == 'mesec':
            diag = (prediction.get('pipeline_diagnostics') or {}).get('findings') or {}
            unknown = [code for code, finding in diag.items() if isinstance(finding, dict) and finding.get('status') == 'unknown']
            stale = False
        else:
            unknown = [code for code, finding in pipeline_diagnostics(case)['findings'].items() if finding['status'] == 'unknown']
            valid_hashes = {hashlib.sha256(json.dumps([case, saved['model'], passes], sort_keys=True).encode()).hexdigest() for passes in (1, 2)}
            stale = saved.get('input_sha256') not in valid_hashes
        for code, counts in totals.items():
            if code in unknown:
                counts['insufficient_evidence'] += 1
            if gold and not stale:
                counts['tp' if code in gold_e and code in predicted else 'fn' if code in gold_e else 'fp' if code in predicted else 'tn'] += 1
        rows.append({
            'case_id': case['case_id'],
            'engine': engine,
            'condition': saved.get('condition') or prediction.get('b2_condition'),
            'gold': sorted(gold),
            'predicted': sorted(predicted),
            'insufficient_evidence': unknown,
            'stale_prediction': stale,
            'exact_match': predicted == gold_e if gold and not stale else None,
            'probe_ids': [probe['probe_id'] for probe in case.get('probe_observations', [])],
        })
    scored_rows = [r for r in rows if r['exact_match'] is not None]
    exact_rate = round(sum(r['exact_match'] for r in scored_rows) / len(scored_rows), 4) if scored_rows else None
    summary = dict(_score_counts(totals), scored_cases=len(scored_rows), exact_match_rate=exact_rate)
    return {'summary': summary, 'cases': rows, 'per_label': {k: dict(v) for k, v in totals.items()}}


def evaluate(folder, annotations, *, b0_folder=None):
    primary = _evaluate_result_file(folder, annotations, 'classification_result.json')
    report = {
        'summary': primary['summary'],
        'cases': primary['cases'],
        'per_label': primary['per_label'],
        'metric_policy': 'Full-label counts include unknowns as missing predictions; insufficient-evidence counts are reported separately. Stale legacy results excluded from accuracy.',
        'causal_probe_contribution': 'Compare matched b0 (classification_result_b0.json) vs b2 (classification_result.json) on the same engine and model.',
    }
    b0 = _evaluate_result_file(b0_folder or folder, annotations, 'classification_result_b0.json')
    if b0['cases']:
        b2_by_id = {r['case_id']: r for r in primary['cases']}
        b0_by_id = {r['case_id']: r for r in b0['cases']}
        diffs = []
        for cid, r2 in b2_by_id.items():
            r0 = b0_by_id.get(cid)
            if not r0:
                continue
            g = {c for c in r2['gold'] if c.startswith('E')}
            p0, p2 = set(r0['predicted']), set(r2['predicted'])
            diffs.append({
                'case_id': cid,
                'gold': r2['gold'],
                'b0_predicted': r0['predicted'],
                'b2_predicted': r2['predicted'],
                'b2_gained_tp': sorted((p2 - p0) & g),
                'b2_lost_tp': sorted((p0 - p2) & g),
                'b2_added_fp': sorted((p2 - p0) - g),
                'b2_removed_fp': sorted((p0 - p2) - g),
            })
        report['b0_comparison'] = {
            'b0_summary': b0['summary'],
            'b2_summary': primary['summary'],
            'delta_micro_f1': round(primary['summary']['micro_f1'] - b0['summary']['micro_f1'], 4),
            'delta_macro_f1': round(primary['summary']['macro_f1_present_labels'] - b0['summary']['macro_f1_present_labels'], 4),
            'per_case_diff': diffs,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--b0-dir', type=Path, default=None,
                        help='Optional directory containing saved classification_result_b0.json files to compare against.')
    parser.add_argument('--annotations', type=Path, default=Path('Annotate_result'))
    args = parser.parse_args()
    report = evaluate(args.output_dir, args.annotations, b0_folder=args.b0_dir)
    _write_json(args.output_dir / 'attribution_evaluation.json', report)
    print(f"Reported {len(report['cases'])} cases in {args.output_dir / 'attribution_evaluation.json'}")
    print(json.dumps(report['summary'], ensure_ascii=False))
    if 'b0_comparison' in report:
        comp = report['b0_comparison']
        print('B0 summary:', json.dumps(comp['b0_summary'], ensure_ascii=False))
        print(f"Delta micro-F1: {comp['delta_micro_f1']:+.4f} | Delta macro-F1: {comp['delta_macro_f1']:+.4f}")


if __name__ == '__main__':
    main()
