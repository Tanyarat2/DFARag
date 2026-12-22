"""Check mtRAG follow-up probe files (format mtrag_probe_v1, see FORMAT.md). Offline, no model calls.

  validate.py requests  <requests.jsonl>  [--data Failure_data/<RAG>.jsonl]
  validate.py responses <responses.jsonl> --requests <requests.jsonl>
Exit code 0 = valid; otherwise every problem is printed, one per line.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

VERSION = 'mtrag_probe_v1'
MAX_PER_CASE = 6
RAGS = ['Raptor', 'HippoRag', 'Vector', 'SelfRAG']
MODES = ['search', 'generate_on_original', 'full_pipeline']
# Optional purpose type of a probe (the condition classifier's question types; never a failure label).
PURPOSES = ['direct_retrieval', 'controlled_reformulation', 'reference_history', 'reference_explicit',
            'evidence_verification', 'answer_coverage']
NEEDS = {'search': ('query_sent', 'retrieved', 'selected'),
         'generate_on_original': ('answer', 'generator_messages'),
         'full_pipeline': ('query_sent', 'retrieved', 'selected', 'answer', 'generator_messages')}
# Gold / label leakage: refused anywhere in a key, and E-codes refused in the request question.
FORBIDDEN_KEY = re.compile(r'gold|label|annotat|reference_answer|failure|judge', re.I)
E_CODE = re.compile(r'\bE(1[0-6]|[1-9])\b')

REQUEST = {
    'type': 'object', 'additionalProperties': False,
    'required': ['format_version', 'request_id', 'case_id', 'rag', 'probe_no', 'mode', 'question', 'history', 'method', 'round'],
    'properties': {
        'format_version': {'const': VERSION}, 'request_id': {'type': 'string', 'minLength': 1},
        'case_id': {'type': 'string', 'minLength': 1}, 'rag': {'enum': RAGS},
        'probe_no': {'type': 'integer', 'minimum': 1, 'maximum': MAX_PER_CASE}, 'mode': {'enum': MODES},
        'question': {'type': 'string', 'minLength': 1}, 'history': {'enum': ['none', 'original']},
        'passage_ids': {'type': 'array', 'minItems': 1, 'items': {'type': 'string'}},
        'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 100}, 'method': {'type': 'string', 'minLength': 1},
        'round': {'type': 'integer', 'minimum': 1, 'maximum': MAX_PER_CASE},
        'based_on': {'type': 'array', 'items': {'type': 'string'}},
        'purpose': {'enum': PURPOSES}},
    'allOf': [{'if': {'properties': {'mode': {'const': 'generate_on_original'}}},
               'then': {'required': ['passage_ids'], 'not': {'required': ['top_k']}},
               'else': {'not': {'required': ['passage_ids']}}}]}

PASSAGE = {'type': 'object', 'required': ['id', 'text', 'rank'],
           'properties': {'id': {'type': 'string'}, 'text': {'type': 'string'},
                          'rank': {'type': 'integer', 'minimum': 1}, 'score': {'type': ['number', 'null']}}}
RESPONSE = {
    'type': 'object', 'additionalProperties': False,
    'required': ['format_version', 'request_id', 'case_id', 'rag', 'mode', 'status', 'error', 'run_info'],
    'properties': {
        'format_version': {'const': VERSION}, 'request_id': {'type': 'string'}, 'case_id': {'type': 'string'},
        'rag': {'enum': RAGS}, 'mode': {'enum': MODES}, 'status': {'enum': ['ok', 'error']},
        'error': {'type': ['string', 'null']}, 'query_sent': {'type': ['string', 'null']},
        'retrieved': {'type': 'array', 'items': PASSAGE}, 'selected': {'type': 'array', 'items': PASSAGE},
        'answer': {'type': ['string', 'null']},
        'generator_messages': {'type': 'array', 'items': {
            'type': 'object', 'required': ['role', 'content'],
            'properties': {'role': {'type': 'string'}, 'content': {'type': 'string'}}}},
        'run_info': {'type': 'object', 'required': ['generator_model', 'timestamp', 'differences'],
                     'properties': {'timestamp': {'type': 'string'}, 'differences': {'type': ['string', 'null']}}}}}

REQ_V, RESP_V = Draft202012Validator(REQUEST), Draft202012Validator(RESPONSE)


def read_jsonl(path):
    rows, errors = [], []
    for n, line in enumerate(Path(path).read_text(encoding='utf-8').split('\n'), 1):
        if line.strip():
            try:
                rows.append((n, json.loads(line)))
            except ValueError as e:
                errors.append(f'line {n}: not JSON ({e})')
    return rows, errors


def norm_q(text):
    return ' '.join(re.sub(r'[^\w\s]', ' ', text.lower()).split())


def forbidden_keys(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if FORBIDDEN_KEY.search(k):
                yield f'{path}/{k}'
            yield from forbidden_keys(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from forbidden_keys(v, f'{path}[{i}]')


def check_requests(rows, data=None):
    errors, ids, per_case, asked = [], Counter(), Counter(), {}
    for n, r in rows:
        errors += [f'line {n}: {e.message}' for e in REQ_V.iter_errors(r)]
        errors += [f'line {n}: forbidden field {k} (no gold/labels)' for k in forbidden_keys(r)]
        if isinstance(r.get('question'), str) and E_CODE.search(r['question']):
            errors.append(f'line {n}: question contains a failure code')
        ids[r.get('request_id')] += 1
        if isinstance(r.get('question'), str):   # same question, same way, same turn = wasted probe
            key = (r.get('case_id'), r.get('mode'), r.get('history'), tuple(r.get('passage_ids') or ()), norm_q(r['question']))
            if key in asked:
                errors.append(f'line {n}: repeats the question of line {asked[key]} (same turn, mode and history)')
            asked.setdefault(key, n)
        per_case[r.get('case_id')] += 1
        if data is not None and isinstance(r.get('case_id'), str):
            row = data.get(r['case_id'])
            if row is None:
                errors.append(f'line {n}: case_id not in the failure data')
                continue
            run = str(row.get('run', row.get('method')) or '')
            if run.removesuffix('_N') != r.get('rag'):   # RAG_N export names its runs '<RAG>_N'
                errors.append(f'line {n}: rag {r.get("rag")} does not match the data ({row.get("run")})')
            selected = [str(p.get('id')) for p in row.get('selected_passages') or []]
            for pid in r.get('passage_ids') or []:
                if pid not in selected:
                    errors.append(f'line {n}: passage_id {pid} is not a selected passage of this turn')
    by_id = {r.get('request_id'): r for _, r in rows if isinstance(r, dict)}
    for n, r in rows:   # a follow-up may build only on earlier rounds of the same turn
        for b in r.get('based_on') or []:
            src = by_id.get(b)
            if src is None:
                errors.append(f'line {n}: based_on {b} is not a request in this file')
            elif src.get('case_id') != r.get('case_id') or not (src.get('round', 0) < r.get('round', 0)):
                errors.append(f'line {n}: based_on {b} must be an earlier round of the same turn')
    errors += [f'request_id {i} used {c} times' for i, c in ids.items() if c > 1]
    errors += [f'case_id {c}: {k} requests (max {MAX_PER_CASE})' for c, k in per_case.items() if k > MAX_PER_CASE]
    return errors


def check_responses(rows, requests):
    errors, seen = [], Counter()
    req = {r['request_id']: r for _, r in requests if isinstance(r, dict) and 'request_id' in r}
    for n, r in rows:
        errors += [f'line {n}: {e.message}' for e in RESP_V.iter_errors(r)]
        errors += [f'line {n}: forbidden field {k} (no gold/labels)' for k in forbidden_keys(r)]
        q = req.get(r.get('request_id'))
        seen[r.get('request_id')] += 1
        if q is None:
            errors.append(f'line {n}: request_id has no request')
            continue
        for k in ('case_id', 'rag', 'mode'):
            if r.get(k) != q.get(k):
                errors.append(f'line {n}: {k} differs from the request')
        if r.get('status') == 'ok':
            for k in NEEDS.get(q['mode'], ()):
                if r.get(k) in (None, []):
                    errors.append(f'line {n}: mode {q["mode"]} needs {k}')
            if q['mode'] == 'generate_on_original' and r.get('retrieved'):
                errors.append(f'line {n}: generate_on_original must not retrieve')
        elif not r.get('error'):
            errors.append(f'line {n}: status error needs an error message')
    errors += [f'request_id {i}: {c} responses' for i, c in seen.items() if c > 1]
    errors += [f'request_id {i}: no response' for i in req if i not in seen]
    return errors


def load_data(path):
    return {json.loads(l)['case_id']: json.loads(l) for l in Path(path).read_text(encoding='utf-8').split('\n') if l.strip()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['requests', 'responses'])
    ap.add_argument('file', type=Path)
    ap.add_argument('--data', type=Path, help='Failure_data/<RAG>.jsonl (requests only)')
    ap.add_argument('--requests', type=Path, help='the requests file (responses only)')
    a = ap.parse_args(argv)
    rows, errors = read_jsonl(a.file)
    if a.kind == 'requests':
        errors += check_requests(rows, load_data(a.data) if a.data else None)
    else:
        if not a.requests:
            ap.error('responses need --requests')
        req_rows, req_errors = read_jsonl(a.requests)
        errors += req_errors + check_responses(rows, req_rows)
    for e in errors:
        print(e)
    print(f'{a.kind}: {len(rows)} lines, {"OK" if not errors else f"{len(errors)} problem(s)"}')
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())
