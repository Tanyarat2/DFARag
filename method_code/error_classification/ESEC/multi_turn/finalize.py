"""MESEC final step: the four add-ons adopted 2026-12-09 (user, "option 1"), in one command, after `run.py`.

Order (each step works on the labels the previous step left in final_detection.failures):
  1. E9 for PARTIAL turns   LLM, 1 call per PARTIAL turn   (check here)
  2. E8 kept-gold rule      free, replaces the engine's E8 (reranking.apply_e8_kept_gold)
  3. E13 -> E12 abstention  free                            (generation.apply_e13_abstention)
  4. E12 reference coverage LLM, 1 call per non-UNANSWERABLE turn, v2 (check here)
All four were decided after seeing human labels (Raptor / HippoRAG); report scores with and without them.
Prompts: prompts.E9_PARTIAL_PROMPT, prompts.E12_COVERAGE_PROMPT. Both checks are code-verified: a 'failure' needs an
exact quote (E9: >= 8 chars of the RAG answer; E12: >= 12 chars of a selected passage, whitespace-normalized),
otherwise the result is 'unknown'.

  python -m error_classification.ESEC.multi_turn.finalize --run <run dir> --input Failure_data/<RAG>.jsonl
        dry run: no model call, prints what each step would touch
  ... --execute [--budget-usd 0.5]     paid (needs the user's go)
  ... --reuse                          no model call: reuse the LLM records already in the run folder
                                       (final_checks.json, or the older e9_partial.json + e12_coverage_v2.json);
                                       checked 2026-12-09: reproduces the final labels of all 201 turns exactly
Writes <run>/final_checks.json (LLM records, cost) and <run>/predictions_final.json. The run's own files are not
changed; refuses to overwrite. Then score: score.py --predictions predictions_final.json --tag _final.
"""
import argparse
import json
import os
import re
from pathlib import Path

from error_classification.ESEC.multi_turn.generation import apply_e13_abstention
from error_classification.ESEC.multi_turn.prompts import E9_PARTIAL_PROMPT, E12_COVERAGE_PROMPT
from error_classification.ESEC.multi_turn.reranking import apply_e8_kept_gold

ROOT = Path(__file__).resolve().parents[3]
E9_POLICY = 'mesec_e9_partial_v1'
E12_POLICY = 'mesec_e12_reference_coverage_v2'   # v2: off-topic / contradicting / unavailable answers are not E12
E12_MIN_QUOTE = 12


def _schema(name, fields):
    return {'name': name, 'strict': True, 'schema': {
        'type': 'object', 'additionalProperties': False, 'required': [*fields, 'decision', 'reason'],
        'properties': {**{f: {'type': ['string', 'null']} for f in fields},
                       'decision': {'type': 'string', 'enum': ['failure', 'no_failure', 'unknown']},
                       'reason': {'type': 'string'}}}}


E9_SCHEMA = _schema('e9_partial', ['answer_quote'])
E9_SCHEMA['schema']['properties']['unavailable_part'] = {'type': 'string'}
E9_SCHEMA['schema']['required'].insert(0, 'unavailable_part')
E12_SCHEMA = _schema('e12_coverage', ['missing_point', 'passage_id', 'passage_quote'])


def load_rows(path):
    text = Path(path).read_text(encoding='utf-8')
    rows = [json.loads(l) for l in text.splitlines() if l.strip()] if str(path).endswith('.jsonl') else json.loads(text)
    return {r['case_id']: r for r in rows}


def norm(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def _common(row):
    history = '\n'.join(f"{m['role']}: {m['content']}" for m in row.get('history') or []) or '(none)'
    gold = row.get('gold_answers') or row.get('gold_answer') or ''
    gold = '\n---\n'.join(gold) if isinstance(gold, list) else str(gold)
    return dict(history=history, question=row['question'], gold=gold, answer=row['answer'])


def passages(row):
    return {str(p.get('id')): p.get('text') or '' for p in row.get('selected_passages') or []}


# ---- E9 for PARTIAL turns ----
def e9_targets(rows, ids):
    return [cid for cid in ids if rows[cid].get('answerability') == 'PARTIAL']


def e9_prompt(row):
    return E9_PARTIAL_PROMPT.format(**_common(row))


def e9_check(raw, row):
    quote, errors = raw.get('answer_quote'), []
    if raw.get('decision') == 'failure':
        if not isinstance(quote, str) or len(quote.strip()) < 8 or quote not in row['answer']:
            errors.append('failure needs an exact answer quote (>= 8 chars) from the original RAG answer')
    return ('unknown' if errors else raw.get('decision', 'unknown')), errors


# ---- E12 reference coverage ----
def e12_targets(rows, ids):
    return [cid for cid in ids if rows[cid].get('answerability') != 'UNANSWERABLE']


def e12_prompt(row):
    ps = '\n\n'.join(f'[{pid}]\n{norm(text)}' for pid, text in passages(row).items()) or '(none)'
    return E12_COVERAGE_PROMPT.format(**_common(row), passages=ps)


def e12_check(raw, row):
    errors = []
    if raw.get('decision') == 'failure':
        text, quote = passages(row).get(str(raw.get('passage_id'))), raw.get('passage_quote')
        if text is None:
            errors.append('failure needs passage_id of a selected passage')
        elif not isinstance(quote, str) or len(norm(quote)) < E12_MIN_QUOTE or norm(quote) not in norm(text):
            errors.append(f'failure needs an exact passage quote (>= {E12_MIN_QUOTE} chars) from that passage')
    return ('unknown' if errors else raw.get('decision', 'unknown')), errors


CHECKS = {'e9_partial': (E9_POLICY, e9_targets, e9_prompt, e9_check, E9_SCHEMA),
          'e12_coverage': (E12_POLICY, e12_targets, e12_prompt, e12_check, E12_SCHEMA)}


def call_checks(rows, ids, run_cfg, budget, effort=None, max_output=4000):
    from openai import OpenAI
    from error_classification.ESEC.multi_turn.run import load_key
    load_key(run_cfg)
    client = OpenAI(base_url=run_cfg['api_base_url'], api_key=os.environ[run_cfg['api_key_env']], max_retries=8)  # 2026-12-18: new-account 429s
    from error_classification.ESEC.multi_turn import rate_gate
    spent, out = 0.0, {}
    for name, (policy, targets, prompt, check, schema) in CHECKS.items():
        records = out[name] = {}
        for cid in targets(rows, ids):
            if spent >= budget:
                records[cid] = dict(status='unknown', errors=['budget reached before this call'])
                continue
            rate_gate.wait()   # no-op unless RATE_GATE_FILE is set (shared limit with the other luna jobs)
            response = client.chat.completions.create(
                model=run_cfg['model'], temperature=0, max_completion_tokens=max_output,
                messages=[{'role': 'user', 'content': prompt(rows[cid])}],
                response_format={'type': 'json_schema', 'json_schema': schema},
                extra_body={'usage': {'include': True}}, **({'reasoning_effort': effort} if effort else {}))
            usage = response.usage.model_dump() if response.usage else {}
            spent += float(usage.get('cost') or 0)
            try:
                raw = json.loads(response.choices[0].message.content)
                status, errors = check(raw, rows[cid])
            except (TypeError, ValueError) as error:
                raw, status, errors = None, 'unknown', [f'invalid JSON: {error}']
            records[cid] = dict(policy=policy, status=status, errors=errors, raw=raw, usage=usage,
                                served_model=getattr(response, 'model', None))
            print(name, cid, status, errors)
    return out, spent


def reuse_checks(run):
    saved = run / 'final_checks.json'
    if saved.exists():
        data = json.loads(saved.read_text())
        return {name: data[name]['records'] for name in CHECKS}, 0.0
    # runs made before finalize.py (2026-12-09): separate files; a merged run (raptor25_final) keeps the E9
    # result only inside predictions_e9_partial.json
    if (run / 'e9_partial.json').exists():
        e9 = json.loads((run / 'e9_partial.json').read_text())['records']
    else:
        p9 = json.loads((run / 'predictions_e9_partial.json').read_text())
        e9 = {c: {'status': v['final_detection']['e9_partial']['status']}
              for c, v in p9.items() if 'e9_partial' in v.get('final_detection', {})}
    return {'e9_partial': e9,
            'e12_coverage': json.loads((run / 'e12_coverage_v2.json').read_text())['records']}, 0.0


def finalize(preds, rows, records, no_gold=False):
    """Apply the four steps in order to a copy of preds. Returns (new preds, per-step changed turn ids).
    no_gold (2026-12-17, run.py --no-gold): only step 3; steps 1 and 4 read the reference answer, step 2 the gold docs."""
    new, changed = json.loads(json.dumps(preds)), {k: [] for k in ('E9', 'E8', 'E13->E12', 'E12')}
    for cid, pred in new.items():
        fd = pred.setdefault('final_detection', {})
        rec = records['e9_partial'].get(cid)
        if rec is not None:
            fd['e9_partial'] = {'policy': E9_POLICY, 'status': rec['status']}
            if rec['status'] == 'failure' and 'E9' not in (fd.get('failures') or []):
                fd['failures'] = sorted(set(fd.get('failures') or []) | {'E9'}, key=lambda x: int(x[1:]))
                changed['E9'].append(cid)
        before = set(fd.get('failures') or [])
        fd.setdefault('failures', [])
        if not no_gold:
            apply_e8_kept_gold(pred, rows[cid])
        if ('E8' in before) != ('E8' in fd['failures']):
            changed['E8'].append(cid)
        if apply_e13_abstention(pred):
            changed['E13->E12'].append(cid)
        rec = records['e12_coverage'].get(cid)
        if rec is not None:
            fd['e12_coverage'] = {'policy': E12_POLICY, 'status': rec['status'],
                                  'engine_e12_before': 'E12' in (fd.get('failures') or [])}
            if rec['status'] == 'failure' and 'E12' not in fd['failures']:
                fd['failures'] = sorted(set(fd['failures']) | {'E12'}, key=lambda x: int(x[1:]))
                changed['E12'].append(cid)
    return new, changed


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--input', help='Failure_data file of the run (default: MESEC.yaml run.input)')
    ap.add_argument('--predictions', default='predictions_by_query.json')
    ap.add_argument('--output', default='predictions_final.json')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='paid: call the model for E9 PARTIAL and E12')
    mode.add_argument('--reuse', action='store_true', help='no call: reuse LLM records already in --run')
    ap.add_argument('--budget-usd', type=float, default=0.5)
    # 2026-12-16: another classifier model (default = MESEC.yaml run.model); defaults keep the old calls unchanged
    ap.add_argument('--model')
    ap.add_argument('--reasoning-effort', choices=('low', 'medium', 'high'))
    ap.add_argument('--max-output-tokens', type=int, default=4000)
    ap.add_argument('--no-gold', action='store_true', help='run made with run.py --no-gold: only the free E13 '
                    'abstention rule (E9 PARTIAL / E12 coverage read the reference, the E8 rule the gold docs); no call')
    a = ap.parse_args(argv)
    run_cfg = yaml.safe_load((ROOT / 'error_classification/conf/MESEC.yaml').read_text())['run']
    if a.model:
        run_cfg['model'] = a.model
    preds = json.loads((a.run / a.predictions).read_text())
    rows = load_rows(ROOT / (a.input or run_cfg['input']))
    ids = list(preds)
    if a.no_gold:
        if a.execute or a.reuse:
            ap.error('--no-gold makes no model call; leave out --execute / --reuse')
        out = a.run / a.output
        if out.exists():
            ap.error(f'refusing to overwrite {out.name}')
        new, changed = finalize(preds, rows, {name: {} for name in CHECKS}, no_gold=True)
        out.write_text(json.dumps(new, indent=2, ensure_ascii=False))
        print({k: len(v) for k, v in changed.items()}, f'no-gold: only E13 abstention; wrote {a.output}')
        return
    if not (a.execute or a.reuse):
        for name, (_, targets, prompt, _, _) in CHECKS.items():
            t = targets(rows, ids)
            print(f'{name}: {len(t)} model calls, {sum(len(prompt(rows[c])) for c in t)} prompt chars')
        empty = {name: {} for name in CHECKS}
        _, changed = finalize(preds, rows, empty)
        print('free rules would change:', {k: len(v) for k, v in changed.items() if k in ('E8', 'E13->E12')})
        return
    outs = [a.run / 'final_checks.json', a.run / a.output]
    if any(p.exists() for p in outs if not (a.reuse and p.name == 'final_checks.json')):
        ap.error('refusing to overwrite ' + ', '.join(p.name for p in outs if p.exists()))
    records, spent = reuse_checks(a.run) if a.reuse else call_checks(rows, ids, run_cfg, a.budget_usd, a.reasoning_effort, a.max_output_tokens)
    new, changed = finalize(preds, rows, records)
    if not (a.run / 'final_checks.json').exists():
        (a.run / 'final_checks.json').write_text(json.dumps(
            {name: dict(policy=CHECKS[name][0], records=records[name]) for name in CHECKS}
            | dict(model=run_cfg['model'], reasoning_effort=a.reasoning_effort, cost_usd=round(spent, 6), reused=a.reuse), indent=2, ensure_ascii=False))
    (a.run / a.output).write_text(json.dumps(new, indent=2, ensure_ascii=False))
    print({k: len(v) for k, v in changed.items()}, f'cost ${spent:.4f}; wrote {a.output}')


if __name__ == '__main__':
    main()
