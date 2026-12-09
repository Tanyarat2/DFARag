"""Check whether the fixed E7/E8 counting rules agree with the human labels, on the PRACTICE set only.

E7 and E8 are decided by Python rules, not by the model (validation/validator.py: reranking_document_metrics):
  E7: at least half of the gold documents that retrieval found are lost by reranking.
  E8: fewer than 2 gold documents in the top 3 reranked results.
This script runs those exact rules on the saved mtRAG runs and compares them with the human 2-of-3 agreement.
It makes no model or API calls. Final test cases are never read.

Run from the project root:
  .venvs/ragchecker-official/bin/python -B -m error_classification.evaluation.check_e7_e8_rules --output RESULT.json
"""
import argparse
import collections
import json
from pathlib import Path

from error_classification.evidence_staged_method.data.multiturn import load_mtrag_cases
from error_classification.evidence_staged_method.validation.validator import reranking_document_metrics
from error_classification.evaluation.evaluate_predictions import ROOT, SPLIT, RAGS, load_truth, prf


def rule_outcome(value):
    return 'unknown' if value is None else ('failure' if value else 'no_failure')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output exists; choose a new path')
    practice = set(json.loads(SPLIT.read_text())['practice']['agreed_case_ids'])
    truth = {case_id: labels for case_id, labels in load_truth().items() if case_id in practice}

    # Load cases exactly as a real run does, with verified answerability from the mtRAG reference tasks.
    tasks = [ROOT / 'dataset/mtrag_reference/generation_tasks' / name for name in ('reference.jsonl', 'RAG.jsonl')]
    recorded = {row['case_id'] for rag in RAGS
                for row in json.loads((ROOT / f'dataset/Failure_data/{rag}.json').read_text())}
    loaded = load_mtrag_cases(ROOT / 'dataset/Failure_data', case_ids=sorted(set(truth) & recorded), answerability_tasks=tasks)
    prepared = {case['case_id']: case for case in loaded}

    cases = []
    for case_id in sorted(truth):
        case = prepared.get(case_id)
        if case is None:
            cases.append(dict(case_id=case_id, status='no_recorded_run'))
            continue
        metrics = reranking_document_metrics(case)
        cases.append(dict(case_id=case_id, status='checked',
                          gold_documents_retrieved=len(metrics['retrieved_gold_document_ids']),
                          gold_documents_in_top3=len(metrics['top_k_gold_document_ids']),
                          lost_fraction=metrics['lost_fraction'], metric_status=metrics['status'],
                          rule={code: rule_outcome(metrics[f'{code.lower()}_failure']) for code in ('E7', 'E8')},
                          human={code: code in truth[case_id] for code in ('E7', 'E8')}))

    checked = [c for c in cases if c['status'] == 'checked']
    summary = {}
    for code in ('E7', 'E8'):
        table = collections.Counter((c['rule'][code], 'human_yes' if c['human'][code] else 'human_no') for c in checked)
        decided = [c for c in checked if c['rule'][code] != 'unknown']
        tp = sum(c['rule'][code] == 'failure' and c['human'][code] for c in decided)
        fp = sum(c['rule'][code] == 'failure' and not c['human'][code] for c in decided)
        fn = sum(c['rule'][code] == 'no_failure' and c['human'][code] for c in decided)
        agree = sum((c['rule'][code] == 'failure') == c['human'][code] for c in decided)
        summary[code] = dict(
            table={f'rule_{rule}__{human}': n for (rule, human), n in sorted(table.items())},
            rule_failure_rate=sum(c['rule'][code] == 'failure' for c in checked) / len(checked) if checked else None,
            human_yes_rate=sum(c['human'][code] for c in checked) / len(checked) if checked else None,
            rule_unknown=sum(c['rule'][code] == 'unknown' for c in checked),
            agreement_when_rule_decides=agree / len(decided) if decided else None,
            **{f'rule_vs_human_{k}': v for k, v in prf(tp, fp, fn).items()})
    gold_counts = collections.Counter(c['gold_documents_retrieved'] for c in checked)
    result = dict(evaluation_set='practice', practice_agreed_cases=len(truth), checked_cases=len(checked),
                  without_recorded_run=len(cases) - len(checked),
                  gold_documents_retrieved_distribution={str(k): v for k, v in sorted(gold_counts.items())},
                  summary=summary, cases=cases,
                  note='Practice set only. Use this to decide whether E7/E8 rules or their scoring should change; record decisions in EVALUATION_RULES.md.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('checked_cases', 'without_recorded_run', 'gold_documents_retrieved_distribution', 'summary')}, indent=2))


if __name__ == '__main__':
    main()
