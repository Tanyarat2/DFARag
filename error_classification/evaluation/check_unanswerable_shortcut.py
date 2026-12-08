"""Check the "unanswerable shortcut" idea against the human labels, on the PRACTICE set only.

Idea being tested: when the dataset verifies a question as UNANSWERABLE and the RAG answered anyway, predict E9
and skip the other stage checks. This script asks how well "E9 only" matches the human 2-of-3 agreement on those
cases, and which other labels the humans added. It makes no model or API calls. Final test cases are never read.

Whether the RAG abstained is NOT decided here: it was judged by reading the 18 answers before the labels were
opened (all 18 substantively answer), and is passed in with --all-answered. Without that flag the script stops.

Run from the project root:
  .venvs/ragchecker-official/bin/python -B -m error_classification.evaluation.check_unanswerable_shortcut \
      --all-answered --output RESULT.json
"""
import argparse
import collections
import json
from pathlib import Path

from error_classification.evidence_staged_method.answerability.metadata import verify_metadata
from error_classification.evidence_staged_method.data.multiturn import load_mtrag_cases
from error_classification.evaluation.evaluate_predictions import ROOT, SPLIT, SCORED, load_truth, prf

STAGE = {**{f'E{i}': 'Chunking' for i in (1, 2, 3)}, **{f'E{i}': 'Retrieval' for i in (4, 5, 6)},
         **{f'E{i}': 'Reranking' for i in (7, 8)}, **{f'E{i}': 'Generation' for i in range(9, 17)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--all-answered', action='store_true',
                        help='Confirm that every unanswerable practice answer was read and none abstained.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.all_answered:
        parser.error('read the answers first and pass --all-answered (abstention is not judged by this script)')
    if args.output.exists():
        parser.error('output exists; choose a new path')
    practice = sorted(json.loads(SPLIT.read_text())['practice']['agreed_case_ids'])
    truth = load_truth()
    tasks = [ROOT / 'dataset/mtrag_reference/generation_tasks' / name for name in ('reference.jsonl', 'RAG.jsonl')]
    loaded = load_mtrag_cases(ROOT / 'dataset/Failure_data', case_ids=practice, answerability_tasks=tasks)
    answerability = collections.Counter(verify_metadata(c).get('answerability') or 'unverified' for c in loaded)
    unanswerable = [c['case_id'] for c in loaded if verify_metadata(c).get('answerability') == 'unanswerable']

    cases, extra = [], collections.Counter()
    tp = fp = fn = 0
    for case_id in unanswerable:
        human = sorted((c for c in truth[case_id] if c in SCORED), key=lambda c: int(c[1:]))
        others = [c for c in human if c != 'E9']
        extra.update(others)
        tp += 'E9' in human; fp += 'E9' not in human; fn += len(others)
        cases.append(dict(case_id=case_id, human_labels=human, shortcut_prediction=['E9'],
                          human_has_e9='E9' in human, missed_by_shortcut=others))
    by_stage = collections.Counter(STAGE[c] for c in extra.elements())
    result = dict(
        evaluation_set='practice', practice_agreed_cases=len(practice),
        answerability=dict(answerability), unanswerable_cases=len(unanswerable),
        abstention_judgment='All unanswerable answers read before labels were opened; none abstained.',
        human_has_e9=sum(c['human_has_e9'] for c in cases),
        human_exactly_e9=sum(c['human_labels'] == ['E9'] for c in cases),
        other_human_labels=dict(extra.most_common()), other_human_labels_by_stage=dict(by_stage),
        shortcut_e9_only=prf(tp, fp, fn), cases=cases,
        note='Practice set only. Scored on E4-E16 as in EVALUATION_RULES.md. Compares the shortcut with the human '
             'labels only: no saved predictions of the current method exist for these cases.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('answerability', 'unanswerable_cases', 'human_has_e9', 'human_exactly_e9',
                                              'other_human_labels', 'other_human_labels_by_stage', 'shortcut_e9_only')}, indent=2))


if __name__ == '__main__':
    main()
