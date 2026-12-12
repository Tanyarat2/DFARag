"""Audit saved V2 classifications and QG; no API calls or generated predictions."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parents[3]
CODES = ('E8', 'E9', 'E12', 'E14')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def confusion(rows, code):
    predicates = {
        'tp': lambda r: code in r['gold'] and code in r['b2'],
        'fp': lambda r: code not in r['gold'] and code in r['b2'],
        'fn': lambda r: code in r['gold'] and code not in r['b2'],
        'tn': lambda r: code not in r['gold'] and code not in r['b2'],
    }
    result = {name: [r['case'] for r in rows if predicate(r)] for name, predicate in predicates.items()}
    tp, fp, fn = (len(result[k]) for k in ('tp', 'fp', 'fn'))
    return dict(result, gold_positive=tp+fn, predicted_positive=tp+fp,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None)


def audit(root):
    metrics = read(root / 'gold_metrics.json')
    rows = metrics['cases']
    assert len(rows) == 16 and metrics['status'] == 'complete'
    report = {'mode': 'offline_observation_only', 'new_model_requests': 0,
        'source_commit': '88a71f8c3be96748e0ce5b6ed0ba43907b6b8073',
        'source_metrics_sha256': hashlib.sha256((root/'gold_metrics.json').read_bytes()).hexdigest(),
        'confusion': {scope: {code: confusion(subset, code) for code in CODES}
            for scope, subset in [('all16', rows), ('aligned15', [r for r in rows if r['primary_alignment_verified']])]},
        'case_observations': [], 'format_replays': []}
    sys.path.insert(0, str(REPOSITORY / 'experiments/native16_v2/runtime'))
    from failure_classification.errorclassification.answerability.assessor import finalize_assessment
    for row in rows:
        folder = root / 'cases' / f'case_{row["case"]:03d}'
        case = read(folder / 'classification_input.json')
        prediction = read(folder / 'classification_result.json')['prediction']
        record, = read(folder / 'diagnostic_results.json')
        assert set(row['b2']) == set(prediction['supported_failures']) | set(prediction['automatically_assigned_failures'])
        checks = (prediction.get('generation_assessment') or {}).get('checks', {})
        diagnostic = prediction['pipeline_diagnostics']
        reranking = diagnostic['reranking']
        answerability = prediction['answerability_assessment']
        observation = {**row, 'question': case['original_question'],
            'original_answer_excerpt': case['original_rag_answer'][:500],
            'user_history': [m['content'] for m in case.get('conversation_history', []) if m.get('role') == 'user'],
            'probes': [t['question'] for t in record['turns']],
            'e12_check': checks.get('E12'), 'e14_check': checks.get('E14'),
            'e9_affected_requirements': [{'requirement': r['requirement'], 'reason': r['reason']}
                for r in prediction.get('e9_assessment', {}).get('affected_requirements', [])],
            'answerability_status': answerability.get('status'),
            'answerability_errors': answerability.get('validation_errors'),
            'reference_documents': diagnostic['document_coverage']['gold_document_ids'],
            'retrieved_reference_documents': reranking['retrieved_gold_document_ids'],
            'possibly_retrieved_reference_documents': reranking['possibly_retrieved_gold_document_ids'],
            'top3_reference_documents': reranking['top_k_gold_document_ids'],
            'computed_e8': reranking['e8_failure'],
            'review_allowed_codes': prediction.get('repair_plan', {}).get('allowed_codes', [])}
        report['case_observations'].append(observation)
        if answerability.get('status') != 'completed':
            outputs = [r['output'] for r in prediction.get('answerability_audit', []) if isinstance(r.get('output'), dict)]
            if not outputs:
                continue
            raw = copy.deepcopy(outputs[-1])
            corrections = 0
            for requirement in raw.get('requirements', []):
                evidence = requirement.get('evidence', [])
                for i, citation in enumerate(evidence):
                    if citation == 'answer_reference_for_behavior_only':
                        evidence[i] = 'answer'
                        corrections += 1
            replay = finalize_assessment(raw, case)
            report['format_replays'].append({'case': row['case'],
                'explicit_answer_aliases_resolved': corrections,
                'before': answerability.get('status'), 'after': replay['status'],
                'remaining_errors': replay.get('validation_errors', []),
                'limitation': 'Format-only replay of an existing model reply; not a new classification or semantic verification.'})
    e8_fp = set(report['confusion']['aligned15']['E8']['fp'])
    report['e8_false_positive_breakdown'] = {
        'no_retrieved_reference_document': [r['case'] for r in report['case_observations']
            if r['case'] in e8_fp and not r['possibly_retrieved_reference_documents']],
        'only_one_retrieved_reference_document': [r['case'] for r in report['case_observations']
            if r['case'] in e8_fp and len(r['possibly_retrieved_reference_documents']) == 1],
        'two_or_more_but_fewer_than_two_in_top3': [r['case'] for r in report['case_observations']
            if r['case'] in e8_fp and len(r['possibly_retrieved_reference_documents']) >= 2]}
    report['named_metric_probe_audit'] = {'case': 16, 'literal_phrase': 'weak understanding',
        'total_probes': len(report['case_observations'][15]['probes']),
        'probes_containing_literal_phrase': sum('weak understanding' in q.lower()
            for q in report['case_observations'][15]['probes']),
        'limitation': 'Literal-preservation observation, not an automated semantic relevance verdict.'}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=REPOSITORY / 'result/question_generation/native16_v2_min1_20261212')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('audit.json'))
    args = parser.parse_args()
    report = audit(args.results)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'confusion': report['confusion']['aligned15'],
        'e8_false_positive_breakdown': report['e8_false_positive_breakdown'],
        'format_replays': report['format_replays'],
        'named_metric_probe_audit': report['named_metric_probe_audit']}, ensure_ascii=False, indent=2))
