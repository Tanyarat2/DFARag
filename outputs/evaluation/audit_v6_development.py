"""Offline development audit using user labels. Never imported by inference."""
import hashlib
import json
from pathlib import Path

root = Path('result/question_generation/raptor_b2_upstream_v6_3')
source = root / 'diagnostic_results.json'
records = json.loads(source.read_text(encoding='utf-8'))
references = {'C11': ['E4', 'E5', 'E10'], 'C15': ['E7', 'E8'], 'C17': ['E9', 'E14']}
rows = []
for record in records:
    name = record['conversation_number']
    labels = record['final_attribution'].get('supported_failures', [])
    original = [c for c in labels if record['failure_type_coverage'][c]['execution'] == 'original_saved_records']
    truth = set(references[name])
    rows.append({
        'case': name, 'reference': references[name], 'displayed_labels': labels,
        'original_execution_labels': original,
        'later_experiment_labels': [c for c in labels if c not in original],
        'displayed_proxy_matches': sorted(truth & set(labels)),
        'same_execution_matches': sorted(truth & set(original)),
        'questions': len(record['turns']),
        'original_stage_audit': record['evidence_case'].get('stage_audit'),
        'reference_field_statuses': {c: {k: record['failure_type_coverage'][c].get(k)
                                       for k in ('result', 'execution', 'reason')}
                                     for c in references[name]},
        'probe_targets': [t['probe_target'] for t in record['turns']],
        'pair_statuses': [p['status'] for p in record.get('upstream_pair_checks', {}).values()],
    })
usage = json.loads((root / 'usage_attempts.json').read_text(encoding='utf-8'))
report = {
    'evaluation_role': 'development',
    'reference_source': 'User-supplied labels; OFFLINE EVALUATION ONLY, not inference inputs',
    'source_run': str(root), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'protocol': records[0]['interview_protocol'], 'rows': rows,
    'displayed_proxy': {
        'matched_labels': sum(len(r['displayed_proxy_matches']) for r in rows),
        'reference_labels': 7, 'predicted_labels': sum(len(r['displayed_labels']) for r in rows),
        'interpretation': 'Different executions combined for display; NOT original-run accuracy.',
    },
    'same_execution': {
        'matched_labels': sum(len(r['same_execution_matches']) for r in rows),
        'reference_labels': 7, 'predicted_labels': sum(len(r['original_execution_labels']) for r in rows),
    },
    'questions': sum(len(r['turns']) for r in records),
    'api_calls_in_saved_run': sum(v.get('api_calls', 0) for attempt in usage for v in attempt.values()),
    'total_tokens_in_saved_run': sum(v.get('total_tokens', 0) for attempt in usage for v in attempt.values()),
    'findings': [
        {'id': 'execution_mismatch',
         'evidence': 'All three original retrieval and reranking traces are missing. All displayed E7/E8 findings concern later saved experiments.',
         'implication': 'Later findings cannot be credited against original-answer causal labels.'},
        {'id': 'E5_overconstrained',
         'evidence': 'The contract requires whole_pool_only_loosely_relevant. C11 rejects E5 because commissions/executive compensation are useful, despite finding most candidates off-request.',
         'implication': 'A useful hit becomes a veto; this universal condition exceeds the low-relevance definition.'},
        {'id': 'E7_essentiality_not_established',
         'evidence': 'C11 calls a dropped commissioned-sales example essential, while selected material contains other compensation arrangements and the request does not require commissions.',
         'implication': 'A unique relevant example is not automatically an essential requirement.'},
        {'id': 'E8_rubric_disagreement',
         'evidence': 'C15 selected passages support its donation requirement, so the judge rejects E8. User gold includes E8.',
         'implication': 'Need an explicit boundary for partial/multi-aspect relevance. Do not relabel valid support as irrelevant to match gold.'},
        {'id': 'E9_E10_evidence_limits',
         'evidence': 'C11 establishes unsupported benefit claims but not invention. C17 lacks observed corpus-wide absence or material ambiguity.',
         'implication': 'Current strict criteria leave these labels unestablished. Rephrasing questions cannot supply missing evidence.'},
        {'id': 'E14_action_alignment_disagreement',
         'evidence': 'C17 alignment probe says the premise challenge is unresolved; the final judge accepts continuing structural-risk explanation as responsive.',
         'implication': 'The final label decision still lacks a reliable operational boundary; neither the probe nor gold should be treated as automatic proof.'},
        {'id': 'question_cost_without_resolution',
         'evidence': '30 probes; C11 reaches 12 questions. No original upstream traces were recovered.',
         'implication': 'Additional questions have no demonstrated attribution benefit. Fixed-record comparisons are not new external evidence.'},
    ],
    'next_validation': 'Resolve provenance and operational label criteria before another paid run. Preserve strict E10 and report grounding gaps separately. Never feed these labels into inference.',
    'model_run_modified': False, 'api_calls_for_this_audit': 0,
}
output = Path('outputs/evaluation/no_gold_v6_failure_audit_20261204.json')
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: report[k] for k in ('displayed_proxy', 'same_execution', 'questions',
                                       'api_calls_in_saved_run', 'total_tokens_in_saved_run')}, indent=2))
print(output)
