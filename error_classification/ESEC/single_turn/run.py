"""SESEC (single-turn ESEC) on Dragon Ball: run and score in ONE file, all cases by default (235).

What it loads
  cases     dataset/singleturn/annotations_with_passages_final_answer.jsonl (one case per line, key query_id).
            Each row goes through build_case_input(); human label fields (error_stage, error_category) are removed
            before the classifier sees the case. Gold docs / reference answer stay (ESEC is allowed to read them).
  settings  error_classification/conf/SESEC.yaml: input, model, endpoint, key name, budget (method options are fixed in this file).
  engine    error_classification/evidence_staged_method/ (StagedFailureClassifier).
  labels    only in `score`: error_category of the same file (one human label per case).

What it compares
  esec   our classifier (always).
  ragec  the original RAGEC (error_classification/RAGEC/), only with --methods esec,ragec.

Commands (from the project root; paid runs need the user's go):
  PY=.venvs/ragchecker-official/bin/python
  $PY -B -m error_classification.ESEC.single_turn.run run   --output <new folder>                  # dry run, no network
  $PY -B -m error_classification.ESEC.single_turn.run run   --output <folder> --mode execute       # paid
  $PY -B -m error_classification.ESEC.single_turn.run run   --output <folder> --resume [...]       # continue a stopped run
  $PY -B -m error_classification.ESEC.single_turn.run score --output <folder>                      # accuracy + P/R/F1
Options: --cases all | 2159,2160,...   --methods esec | esec,ragec   --budget-usd N
"""
import argparse
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import re
import socket
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
import yaml
CONFIG = yaml.safe_load((ROOT / 'error_classification/conf/SESEC.yaml').read_text())
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

from error_classification.evidence_staged_method.data.case_io import build_case_input
from error_classification.evidence_staged_method.data.models import ConversationTurn
from error_classification.evidence_staged_method.pipeline import staged
from error_classification.ESEC.multi_turn import reranking
from error_classification.ESEC.multi_turn.prompts import E8_PROF

# Professor's E8 rule (user, 2026-12-08), same as MESEC: more than 50% of the retrieved gold documents must be in the
# reranked top 3, and no E8 when E7 already explains it. Replaces the frozen min(2, n) rule. Checked on all 235 cases:
# it only removes E8 (55 -> 19 firings, all 36 removed are explained by E7) and ESEC never output E8 in its saved
# results, so the saved labels (ESEC_dragonball) are unchanged by this switch.
reranking.install(E8_PROF)
StagedFailureClassifier = staged.StagedFailureClassifier

SOURCE = ROOT / CONFIG['case_source']
HUMAN_FIELDS = ('error_category', 'error_stage')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def load_rows():
    return {str(json.loads(l)['query_id']): json.loads(l) for l in SOURCE.read_text().splitlines() if l.strip()}


def code(label):
    m = re.match(r'\s*(E\d+)\b', str(label or ''))
    return m.group(1) if m else None


# ------------------------------------------------------------------ ESEC ------------------------------------------
# ESEC method options, fixed in code (= ours_v2): E9 shortcut, compact prompts, E1 anchor rule, E7 document rule.
ESEC_OPTIONS = dict(max_passes=2, max_failures=16, unanswerable_shortcut=True, compact_primary_prompt=True,
                    compact_generation_prompt=True, chunking_anchor_rule=True, e7_document_rule=True)


def run_esec(case, runner, case_dir):
    result, audit = StagedFailureClassifier(runner, method='b0', **ESEC_OPTIONS).classify(
        ConversationTurn.from_case_input(copy.deepcopy(case)))
    write(case_dir / 'esec/result.json', result)
    write(case_dir / 'esec/audit.json', audit)
    return dict(primary_failure=result.get('primary_failure'), supported_failures=result.get('supported_failures'),
                label_check_status=result.get('label_check_status'), api_calls=getattr(runner, 'api_calls', None))


class FakeRunner:
    """Dry run: valid 'unknown' replies for every ESEC request."""
    model, temperature_policy, api_calls = 'offline-dryrun', 'send', 0

    def __init__(self, case):
        self.case = case

    def ask_json(self, **request):
        stage = request['stage']
        unknown = dict(status='unknown', reason='Dry run.', evidence=[])
        if stage.startswith('staged_fact_map'):
            value = {'facts': [dict(fact_id='target', requirement=self.case['original_question'], source_status='unknown',
                                    expected_answer=None, supporting_text=None, source_refs=[], reason='Dry run.')]}
        elif stage.startswith('staged_fact_trace'):
            value = {'traces': [dict(fact_id='target', **{n: dict(status='unknown', reason='Dry run.', matches=[])
                                                          for n in ('indexed', 'retrieval', 'generator')})]}
        elif stage.startswith(('staged_chunking', 'staged_retrieval')):
            codes = ['E1', 'E2', 'E3'] if stage.startswith('staged_chunking') else ['E5', 'E6']
            value = {'checks': {c: dict(unknown) for c in codes}}
        elif stage.startswith('staged_answer_sources'):
            value = {'claims': [], 'reason': 'Dry run.'}
        elif stage.startswith('staged_generation'):
            value = dict(requirements=[dict(fact_id='target', response_behavior='unknown', acknowledged_limitation=False,
                                            answer_assertion=self.case['original_rag_answer'], limitation_quote=None)],
                         primary_failure=None, reason='Dry run.', claims=[], omissions=[], findings=[])
        elif stage.startswith('staged_cross_stage_primary'):
            value = dict(primary_failure=None, reason='Dry run.', answer_quote=None, fact_ids=[], evidence=[])
        elif stage.startswith('e9_gold_answer'):
            value = dict(response_behavior='unknown', acknowledged_limitation=False, answer_assertion=None,
                         limitation_quote=None, reason='Dry run.')
        else:
            raise AssertionError('no fake reply for stage ' + stage)
        return {'parsed': value}


# ------------------------------------------------------------------ RAGEC (optional) ------------------------------
def ragec_live(key):
    from openai import OpenAI
    def complete(messages, max_tokens):
        with OpenAI(api_key=key, base_url=CONFIG['api_base_url'], max_retries=0, timeout=180) as client:
            r = client.chat.completions.create(model=CONFIG['model'], messages=messages, max_completion_tokens=max_tokens)
        return r.choices[0].message.content, (r.usage.model_dump() if r.usage else None)
    return complete


def ragec_fake(messages, max_tokens):
    text = messages[-1]['content']
    ids = re.findall(r'\[(\d+_\d+)\]', text)
    if '## Task: Find Relevant Chunks' in text:
        return (f'Relevant Chunks: [{ids[0]}]' if ids else 'Relevant Chunks: []'), {'cost': 0}
    if 'whether the concept given is contained' in text:
        return '\n'.join(f'[{i}] True' for i in dict.fromkeys(ids)), {'cost': 0}
    if 'distinct concepts' in text:
        return 'dry run concept one\ndry run concept two', {'cost': 0}
    names = text.rsplit('Your answer should only contain one of the followings', 1)[-1].lstrip(':, \n')
    return names.split(',')[0].strip(), {'cost': 0}


def run_ragec(row, caller, case_dir):
    from error_classification.RAGEC.adapter import classify
    row = {k: v for k, v in copy.deepcopy(row).items() if k not in HUMAN_FIELDS}
    result = classify(row, caller)
    write(case_dir / 'ragec/result.json', dict(result, calls=caller.log))
    return {k: result.get(k) for k in ('primary_failure', 'detected_failures', 'status')}


# ------------------------------------------------------------------ run -------------------------------------------
def cmd_run(args):
    rows = load_rows()
    ids = list(rows) if args.cases == 'all' else [c.strip() for c in args.cases.split(',') if c.strip()]
    methods = {m.strip() for m in args.methods.split(',') if m.strip()}
    if not methods or methods - {'esec', 'ragec'}:
        raise SystemExit('--methods must be esec or esec,ragec')
    if args.output.exists() and not args.resume:
        raise SystemExit('output exists; choose a new folder or add --resume')
    execute = args.mode == 'execute'
    cases = {}
    for q in ids:
        case = build_case_input({k: v for k, v in rows[q].items() if k not in HUMAN_FIELDS})
        if any(f in json.dumps(case) for f in HUMAN_FIELDS):
            raise SystemExit(f'{q}: a human label field survived in the input')
        cases[q] = case
    guard = key = None
    if execute:
        from dotenv import dotenv_values
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        key_env = CONFIG['api_key_env']
        if not os.environ.get(key_env):
            value = dotenv_values(ROOT / CONFIG['key_file']).get(key_env) if (ROOT / CONFIG['key_file']).is_file() else None
            if value:
                os.environ[key_env] = value
        if not os.environ.get(key_env):
            raise SystemExit(f'{key_env} not found; no request made')
        key = os.environ[key_env]
        check_openrouter_allowance(CONFIG['api_base_url'], key, args.budget_usd)
        guard = SpendingGuard(args.budget_usd)
    summary_path = args.output / 'summary.json'
    summary = json.loads(summary_path.read_text()) if args.resume and summary_path.exists() else \
        dict(mode=args.mode, methods=sorted(methods), model=CONFIG['model'] if execute else 'offline-dryrun',
             esec_options=ESEC_OPTIONS, e8_policy=reranking.POLICY, human_labels_read=False, cases={})
    summary['cases'] = {q: e for q, e in summary['cases'].items() if 'error' not in e}
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if not execute:
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('dry run: network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('dry run: network denied')))
        for n, q in enumerate(ids, 1):
            if q in summary['cases']:
                continue
            case_dir, entry = args.output / q, {}
            try:
                if execute:
                    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
                    runner = MultiturnRunner(CONFIG['model'], [], [], api_base_url=CONFIG['api_base_url'],
                                             api_key_env=CONFIG['api_key_env'], temperature_policy='send',
                                             cache_namespace='esec_single_turn',
                                             cache_path=str(case_dir / 'private/esec_cache.json'),
                                             checkpoint_path=str(case_dir / 'private/esec_requests.jsonl'), spending_guard=guard)
                else:
                    runner = FakeRunner(cases[q])
                entry['esec'] = run_esec(cases[q], runner, case_dir)
                if 'ragec' in methods:
                    from error_classification.RAGEC.adapter import Caller
                    caller = Caller(ragec_live(key) if execute else ragec_fake, guard,
                                    model=CONFIG['model'] if execute else 'offline-dryrun')
                    entry['ragec'] = run_ragec(rows[q], caller, case_dir)
            except Exception as error:      # stop on the first error or budget stop; --resume retries it
                entry['error'] = dict(type=type(error).__name__, message=str(error)[:300])
                summary['cases'][q] = entry
                write(summary_path, summary)
                print(f'stopped at {q}: {entry["error"]}')
                break
            summary['cases'][q] = entry
            if guard:
                summary['spending_usd'] = float(guard.spent)
            write(summary_path, summary)
            print(f'[{n}/{len(ids)}] {q} ' + ' '.join(f'{m}={r.get("primary_failure")}' for m, r in entry.items()), flush=True)
    write(args.output / 'predictions.json', {q: e for q, e in summary['cases'].items() if 'error' not in e})
    print(f"done: {sum('error' not in e for e in summary['cases'].values())}/{len(ids)} cases -> {args.output}/predictions.json")


# ------------------------------------------------------------------ score -----------------------------------------
def score(pred, human, list_key):
    """pred: {case: {primary_failure, <list_key>}}; human: {case: code}. Accuracy + macro P/R/F1 on the main label."""
    qs = [q for q in pred if q in human]
    labels = sorted({human[q] for q in qs} | {pred[q].get('primary_failure') for q in qs} - {None}, key=lambda c: int(c[1:]))
    per = {}
    for c in labels:
        tp = sum(pred[q].get('primary_failure') == c and human[q] == c for q in qs)
        fp = sum(pred[q].get('primary_failure') == c and human[q] != c for q in qs)
        fn = sum(pred[q].get('primary_failure') != c and human[q] == c for q in qs)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[c] = dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0, support=tp + fn)
    # macro over every label in human ∪ predicted (sklearn default): a label only the method uses counts with F1 0
    mean = lambda k: sum(per[c][k] for c in labels) / len(labels) if labels else None
    return dict(cases=len(qs), main_correct=sum(pred[q].get('primary_failure') == human[q] for q in qs),
                accuracy=sum(pred[q].get('primary_failure') == human[q] for q in qs) / len(qs) if qs else None,
                found_anywhere=sum(human[q] in (pred[q].get(list_key) or []) for q in qs),
                macro_precision=mean('precision'), macro_recall=mean('recall'), macro_f1=mean('f1'), per_label=per)


def cmd_score(args):
    pred = json.loads((args.output / 'predictions.json').read_text())
    human = {q: code(r.get('error_category')) for q, r in load_rows().items()}
    out = {}
    for m, list_key in (('esec', 'supported_failures'), ('ragec', 'detected_failures')):
        p = {q: e[m] for q, e in pred.items() if e.get(m)}
        if p:
            out[m] = score(p, human, list_key)
            s = out[m]
            print(f"{m:6} cases {s['cases']}  main {s['main_correct']} (acc {s['accuracy']:.3f})  found {s['found_anywhere']}  "
                  f"P {s['macro_precision']:.3f}  R {s['macro_recall']:.3f}  F1 {s['macro_f1']:.3f}")
    write(args.output / 'score.json', out)
    table = ['| Method | Main correct | Acc | Macro-P | Macro-R | Macro-F1 | Found anywhere |', '|---|---|---|---|---|---|---|']
    table += [f"| {m.upper()} | {s['main_correct']}/{s['cases']} | {s['accuracy']:.3f} | {s['macro_precision']:.3f} | "
              f"{s['macro_recall']:.3f} | {s['macro_f1']:.3f} | {s['found_anywhere']}/{s['cases']} |" for m, s in out.items()]
    (args.output / 'metrics.md').write_text('# Metrics (main label vs human label; macro over human ∪ predicted labels)\n\n'
                                            + '\n'.join(table) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'score'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--cases', default='all')
    parser.add_argument('--methods', default='esec')
    parser.add_argument('--budget-usd', type=float, default=CONFIG['budget_usd'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cmd_run(args) if args.command == 'run' else cmd_score(args)


if __name__ == '__main__':
    main()
