"""Main comparison (CLAUDE.md section 1): classify the ORIGINAL failed answer with the frozen ours_v2 classifier
through the U1 adapter, once per condition: B0 (dataset only) and B0+B2 (+ the follow-up Q&A package); B0+B1 when a
B1 package folder is given. Same classifier, same options, same model; only the extra evidence changes.

  dry run (free; fake classifier replies, no network):
    /usr/bin/python3.12 -B question_generation_workflow/condition_comparison/classify_conditions.py \
        --b2 question_generation_workflow/b2_label_pair_probe/b2_packages/tuning50_v8_1_goldfree_r1 --output <scratch dir>
  paid run (only after the user's explicit go; needs question_generation_workflow/condition_comparison/approval.json):
    source .envrc; .venvs/ragchecker-official/bin/python -B question_generation_workflow/condition_comparison/classify_conditions.py --mode execute \
        --b2 question_generation_workflow/b2_label_pair_probe/b2_packages/tuning50_v8_1_goldfree_r1 --budget-usd 3 \
        --output result/error_classification_other/condition_comparison/tuning50_v8_1_r1
  reuse B0 from an earlier run (B0 prompts are byte-identical, so B0 is not paid again):
    ... --b0-from result/error_classification_other/condition_comparison/tuning50_v8_1_r1 --b1 <B1 packets> --b2 <B2 packages>

Rules:
  - Tuning cases only (development 10 + practice 40) unless --split held_out is given (once, after freezing).
  - A case whose B2 package has no question gets exactly the B0 input, so its B0+B2 result IS its B0 result
    (reused, not re-asked; marked reused_b0=true). This keeps the comparison from measuring sampling noise.
  - Human labels are never read here; score with score_conditions.py.
  - Refuses to overwrite --output. One spending guard for every call; it stops before the next request once the
    budget is reached.
Outputs: <output>/<case>/<condition>/classification.json, <output>/predictions_<condition>.json, summary.json.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KH = ROOT / 'question_generation_workflow/b2_dynamic_method'
SMALL3 = KH / 'development/dragonball_b2_small3_20261127'
sys.path[:0] = [str(KH), str(ROOT), str(HERE.parent), str(SMALL3)]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

from integration.classifier_routing import ClassifierExperiment                         # noqa: E402
from integration.condition_evidence import FrozenBase, base_projection                  # noqa: E402
from integration.unified_classification import UnifiedClassifierRouter                 # noqa: E402
from error_classification.evidence_staged_method.data.case_io import build_case_input  # noqa: E402
from run_small3 import (FakeClassifier, experiment, CLASSIFIER_VERSION, OURS, MODEL, BASE_URL, KEY_ENV,  # noqa: E402
                        DRY_MODEL, DRY_URL)

SOURCE = ROOT / 'dataset/singleturn/annotations_with_passages_final_answer.jsonl'
SPLIT = ROOT / 'dataset/singleturn/splits/dragonball_split_v1.json'
APPROVAL = HERE / 'approval.json'


def ids(split):
    s = json.loads(SPLIT.read_text())
    return [str(c) for c in (s['development'] + s['practice'] if split == 'tuning' else s[split])]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def real_classifier(guard, case_dir, name):
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
    return MultiturnRunner(MODEL, [], [], api_base_url=BASE_URL, api_key_env=KEY_ENV, temperature_policy='send',
                           cache_namespace='U1_conditional_advisory_v1',
                           cache_path=str(case_dir / f'private/{name}_cache.json'),
                           checkpoint_path=str(case_dir / f'private/{name}_requests.jsonl'), spending_guard=guard)


class DryClassifier(FakeClassifier):
    """FakeClassifier plus an 'unknown' reply for the E9 answerability stage (dry runs only)."""
    def ask_json(self, **request):
        if request['stage'].startswith('e9_gold_answer'):
            self.requests.append(request['stage'])
            return {'parsed': dict(response_behavior='unknown', acknowledged_limitation=False, answer_assertion=None,
                                   limitation_quote=None, reason='Dry run.')}
        return super().ask_json(**request)


def short(result):
    p = result['prediction'] or {}
    return dict(primary_failure=p.get('primary_failure'), supported_failures=p.get('supported_failures') or [])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--b2', type=Path, help='B2 package folder (<case>.json), e.g. b2_packages/tuning50_v8_1_goldfree_r1')
    parser.add_argument('--b1', type=Path, help='B1 package folder (<case>.json), when available')
    parser.add_argument('--b0-from', type=Path, help='earlier U1 run folder whose predictions_B0.json is reused '
                        'instead of classifying B0 again (B0 prompts are byte-identical to ours_v2)')
    parser.add_argument('--split', choices=('tuning', 'held_out'), default='tuning')
    parser.add_argument('--cases', help='comma-separated subset of the split')
    parser.add_argument('--budget-usd', type=float, default=3.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    selected = ids(args.split)
    if args.cases:
        wanted = args.cases.split(',')
        if not set(wanted) <= set(selected):
            parser.error(f'cases outside the {args.split} split: {sorted(set(wanted) - set(selected))}')
        selected = wanted
    arms = [('B0', None)] + [(n, f) for n, f in (('B1', args.b1), ('B2', args.b2)) if f]
    execute = args.mode == 'execute'
    guard = None
    if execute:
        approval = json.loads(APPROVAL.read_text()) if APPROVAL.exists() else {}
        if approval.get('status') != 'approved' or approval.get('split') != args.split or approval.get('model') != MODEL \
                or not 0 < args.budget_usd <= float(approval.get('budget_usd', 0)):
            parser.error('approval.json must be status "approved", for this split and model, with budget >= --budget-usd')
        if args.split == 'held_out' and not approval.get('methods_frozen'):
            parser.error('held-out needs methods_frozen=true in approval.json')
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        check_openrouter_allowance(BASE_URL, os.environ[KEY_ENV], args.budget_usd)
        guard = SpendingGuard(args.budget_usd)
    old_b0 = None
    if args.b0_from:
        old_b0 = json.loads((args.b0_from / 'predictions_B0.json').read_text())
        old_summary = json.loads((args.b0_from / 'summary.json').read_text())
        missing = [c for c in selected if c not in old_b0]
        if missing:
            parser.error(f'--b0-from has no B0 prediction for {missing}')
        if old_summary.get('split') != args.split or old_summary.get('classifier') != json.loads(json.dumps(dict(version=CLASSIFIER_VERSION, options=OURS), default=str)):
            parser.error('--b0-from run used another split or classifier version/options')
        if execute and old_summary.get('model') != MODEL:
            parser.error('--b0-from run used another model')
    args.output.mkdir(parents=True)   # refuses to overwrite
    model, url = (MODEL, BASE_URL) if execute else (DRY_MODEL, DRY_URL)
    source = {str(json.loads(l)['query_id']): json.loads(l) for l in SOURCE.read_text().splitlines() if l.strip()}
    predictions = {name: {} for name, _ in arms}
    summary = dict(mode=args.mode, split=args.split, model=model, classifier=dict(version=CLASSIFIER_VERSION, options=OURS),
                   b1=str(args.b1) if args.b1 else None, b2=str(args.b2) if args.b2 else None,
                   b0_from=str(args.b0_from) if args.b0_from else None, cases={})
    with ExitStack() as stack:
        if not execute:   # no network at all in a dry run
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('network denied')))
        for case_id in selected:
            started, case_dir = time.monotonic(), args.output / case_id
            case = build_case_input(source[case_id])
            native = base_projection(case)
            router = UnifiedClassifierRouter(ClassifierExperiment.from_dict(experiment(model, url)), key_order_reference=native)
            base = FrozenBase.from_case(native)
            row = {}
            try:
                for name, folder in arms:
                    if name == 'B0' and old_b0 is not None:
                        predictions['B0'][case_id] = dict(old_b0[case_id])
                        row['B0'] = dict(old_b0[case_id], reused_from=str(args.b0_from))
                        continue
                    package = {}
                    if folder is not None:
                        path = folder / f'{case_id}.json'
                        package = json.loads(path.read_text()) if path.exists() else {}
                    if name != 'B0' and not package.get('subquestions'):
                        predictions[name][case_id] = predictions['B0'][case_id]
                        row[name] = dict(predictions['B0'][case_id], reused_b0=True, questions=0)
                        continue
                    runner = real_classifier(guard, case_dir, name) if execute else DryClassifier(case)
                    result = router.classify('single_turn', name, base.condition(name, package), runner)
                    write(case_dir / f'{name}/classification.json', result)
                    predictions[name][case_id] = short(result)
                    row[name] = dict(short(result), reused_b0=False, questions=len(package.get('subquestions', [])))
                row['seconds'] = round(time.monotonic() - started, 1)
            except Exception as error:   # keep going; the case is reported as failed
                row['error'] = f'{type(error).__name__}: {error}'[:500]
                if guard is not None and 'budget' in str(error).lower():
                    summary['cases'][case_id] = row
                    print(case_id, 'STOP', row['error'], flush=True)
                    break
            summary['cases'][case_id] = row
            print(case_id, ' '.join(f"{n}={row.get(n, {}).get('primary_failure')}" for n, _ in arms),
                  row.get('error', ''), flush=True)
    for name, preds in predictions.items():
        write(args.output / f'predictions_{name}.json', preds)
    if guard is not None:
        summary['spending'] = dict(budget_usd=float(guard.budget), reported_usd=float(guard.spent),
                                   responses_without_cost=guard.unknown_cost_responses)
    summary['failed_cases'] = [c for c, r in summary['cases'].items() if 'error' in r]
    write(args.output / 'summary.json', summary)
    print(json.dumps(dict(cases=len(summary['cases']), failed=summary['failed_cases'], spending=summary.get('spending'))))


if __name__ == '__main__':
    main()
