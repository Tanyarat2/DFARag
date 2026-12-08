"""Score saved mtRAG predictions against the human agreement, following dataset/evaluation_split/EVALUATION_RULES.md.

  - Scores E4-E16 only. E1-E3 cannot be assessed from mtRAG reference passages; they are reported separately.
  - Reports the "don't know" rate per label (from each prediction's label_check_status) and a decided-only score.
  - Uses the practice set by default. The final test set is refused unless --final-test is given.
  - A missing or invalid prediction counts as an abstention: its human labels count as misses.

Usage (from the project root):
  python3 -m error_classification.evaluation.evaluate_predictions \
      --predictions RUN/predictions_by_query.json [--case-ids IDS.json] [--final-test] --output RESULT.json

--predictions: JSON object {case_id: prediction}. A prediction is the classifier result
  (with supported_failures), or an object holding it under "prediction".
--case-ids: optional JSON list restricting scoring to some cases of the chosen set (for example a small pilot).
"""
import argparse
import hashlib
import json
from pathlib import Path


def counts(predicted, truth, exact_available=True):
    """Set precision/recall/F1 of one case's labels. Copied unchanged (2026-12-08) from the old A/C pilot
    (evidence_staged_method/pilots/.../consensus_20261126_01/evaluate.py), which was moved to the trash."""
    p, t = set(predicted), set(truth); tp = p & t; fp = p - t; fn = t - p
    precision = len(tp) / (len(tp) + len(fp)) if tp or fp else 0.0
    recall = len(tp) / (len(tp) + len(fn)) if tp or fn else 0.0
    f1 = 2 * len(tp) / (2 * len(tp) + len(fp) + len(fn)) if tp or fp or fn else 0.0
    return dict(TP=sorted(tp), FP=sorted(fp), FN=sorted(fn), tp=len(tp), fp=len(fp), fn=len(fn),
        precision=precision, recall=recall, f1=f1, exact_match=exact_available and p == t,
        precision_defined=bool(tp or fp), recall_defined=bool(tp or fn), f1_defined=bool(tp or fp or fn))


ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / 'dataset/evaluation_split/evaluation_split.json'
AGREEMENT = ROOT / 'dataset/final_failure_agreement'
RAGS = ('Vector', 'HippoRag', 'Raptor', 'SelfRAG')
ALL_LABELS = tuple(f'E{i}' for i in range(1, 17))
NOT_ASSESSABLE = ('E1', 'E2', 'E3')
SCORED = tuple(code for code in ALL_LABELS if code not in NOT_ASSESSABLE)


def ratio(n, d):
    return n / d if d else 0.0


def prf(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def load_truth():
    truth = {}
    for rag in RAGS:
        for record in json.loads((AGREEMENT / f'final_annotate_agreement_{rag}.json').read_text())['cases']:
            if record['primary_evaluation_eligible']:
                truth[record['case_id']] = record['consensus_labels']
    return truth


def unwrap(value):
    if isinstance(value, dict) and 'supported_failures' not in value and isinstance(value.get('prediction'), dict):
        return value['prediction']
    return value


def evaluate(predictions, case_ids, truth):
    cases = []
    for case_id in case_ids:
        human = truth[case_id]
        raw = unwrap(predictions.get(case_id))
        labels = raw.get('supported_failures') if isinstance(raw, dict) else None
        status = 'available' if isinstance(labels, list) else ('missing_prediction' if raw is None else 'invalid_prediction')
        labels = labels if isinstance(labels, list) else []
        checks = ((raw or {}).get('label_check_status') or {}).get('labels') if isinstance(raw, dict) else None
        scored = counts([c for c in labels if c in SCORED], [c for c in human if c in SCORED], status == 'available')
        unknown = sorted(c for c in SCORED if checks and checks.get(c, {}).get('check') == 'unknown') if checks else None
        cases.append(dict(case_id=case_id, prediction_status=status, human_labels=human, predicted_labels=sorted(set(labels)),
                          scored=scored, unknown_labels=unknown,
                          not_assessable=dict(predicted=[c for c in labels if c in NOT_ASSESSABLE],
                                              human=[c for c in human if c in NOT_ASSESSABLE])))

    per_label = {}
    for code in SCORED:
        tp = sum(code in c['scored']['TP'] for c in cases)
        fp = sum(code in c['scored']['FP'] for c in cases)
        fn = sum(code in c['scored']['FN'] for c in cases)
        reported = [c for c in cases if c['unknown_labels'] is not None]
        per_label[code] = dict(prf(tp, fp, fn), human_positive=tp + fn, predicted_positive=tp + fp,
                               dont_know=sum(code in c['unknown_labels'] for c in reported),
                               dont_know_rate=ratio(sum(code in c['unknown_labels'] for c in reported), len(reported)) if reported else None)

    reported = [c for c in cases if c['unknown_labels'] is not None]
    decided = dict(tp=0, fp=0, fn=0)
    for c in reported:
        for key, name in (('tp', 'TP'), ('fp', 'FP'), ('fn', 'FN')):
            decided[key] += sum(code not in c['unknown_labels'] for code in c['scored'][name])
    total = {key: sum(c['scored'][key] for c in cases) for key in ('tp', 'fp', 'fn')}
    return dict(
        scored_labels=list(SCORED), not_assessable_labels=list(NOT_ASSESSABLE),
        evaluated_cases=len(cases),
        missing_or_invalid_predictions=sum(c['prediction_status'] != 'available' for c in cases),
        micro=prf(**total),
        macro_f1=sum(p['f1'] for p in per_label.values()) / len(SCORED),
        exact_match_rate=ratio(sum(c['scored']['exact_match'] for c in cases), len(cases)),
        dont_know=dict(cases_reporting_status=len(reported),
                       rate=ratio(sum(len(c['unknown_labels']) for c in reported), len(reported) * len(SCORED)) if reported else None,
                       note='Share of scored labels where the stage check said unknown. None when predictions carry no label_check_status.'),
        decided_only=dict(prf(**decided), note='Counts only labels the classifier decided (not unknown). Report next to micro, never instead.')
            if reported else None,
        not_assessable_summary={code: dict(predicted=sum(code in c['not_assessable']['predicted'] for c in cases),
                                           human=sum(code in c['not_assessable']['human'] for c in cases)) for code in NOT_ASSESSABLE},
        per_label=per_label, cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--case-ids', type=Path)
    parser.add_argument('--final-test', action='store_true', help='Score the final test set. Use once, at the end.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output exists; choose a new path')
    split = json.loads(SPLIT.read_text())
    chosen = 'final_test' if args.final_test else 'practice'
    allowed = split[chosen]['agreed_case_ids']
    case_ids = allowed
    if args.case_ids:
        requested = json.loads(args.case_ids.read_text())
        outside = [c for c in requested if c not in allowed]
        if outside:
            parser.error(f'case ids not in the {chosen} set (or not agreed): ' + ', '.join(outside[:5]))
        case_ids = requested
    predictions = json.loads(args.predictions.read_text())
    result = evaluate(predictions, case_ids, load_truth())
    result.update(evaluation_set=chosen, rules='dataset/evaluation_split/EVALUATION_RULES.md',
                  predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                  split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('evaluation_set', 'evaluated_cases', 'missing_or_invalid_predictions',
                                              'micro', 'macro_f1', 'dont_know')}, indent=2))


if __name__ == '__main__':
    main()
