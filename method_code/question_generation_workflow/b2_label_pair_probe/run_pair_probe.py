"""Run pair probes (version 1) on Dragon Ball cases on top of ours_v2's saved main labels.

Modes:
  --mode dry-run  (default) no API call and no network; fake model replies. RAG fake by default, or the real local
                  Dragon Ball RAG with --rag real (GPU, free).
  --mode execute  real calls to openai/gpt-5.6-luna through OpenRouter (key from JEV_API_KEY) and the real local RAG.
                  Requires question_generation_workflow/b2_label_pair_probe/approval.json (status "approved", these cases, the model,
                  a budget of at least --budget-usd). One spending guard covers every call; it stops before the next
                  request once the budget is reached (one in-flight request can still exceed it).

Cases: the 50 development + practice cases of dataset/singleturn/splits/dragonball_split_v1.json by default
(tuning cases), or --cases 2159,2276. Human failure labels are never read here (see score_pair_probe.py).
Outputs go to --output (refuses to overwrite): <case>/decision.json, <case>/calls.jsonl, predictions.json, summary.json.

Run from the project root, e.g.
  .venvs/ragchecker-official/bin/python -B question_generation_workflow/b2_label_pair_probe/run_pair_probe.py --output question_generation_workflow/b2_label_pair_probe/dry_run/fake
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
sys.path[:0] = [str(ROOT), str(HERE.parent)]
from b2_label_pair_probe import method, method_v4, method_v5, method_v6, method_v7, method_v8, prompts   # noqa: E402
from error_classification.evidence_staged_method.data.case_io import build_case_input  # noqa: E402

MODEL = 'openai/gpt-5.6-luna'
BASE_URL = 'https://openrouter.ai/api/v1'
KEY_ENV = 'JEV_API_KEY'
MAX_TOKENS = 8000
SPLIT = ROOT / 'dataset/singleturn/splits/dragonball_split_v1.json'
SOURCE = ROOT / 'dataset/singleturn/annotations_with_passages_final_answer.jsonl'
OURS_V2 = ROOT / ('result/error_classification_other/ours_vs_dragon_dragonball_20261127/ragec_vs_ours_page/'
                  'replay_dev_practice/replay_summary.json')
PROBE_DIR = ROOT / 'question_generation_workflow/b2_dynamic_method/development/dragonball_b2_small3_20261127'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


# ------------------------------------------------------------------ model calls ------------------------------------
class RealLLM:
    def __init__(self, guard):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ[KEY_ENV], base_url=BASE_URL, max_retries=8, timeout=300)  # 2026-12-18: new-account 429s
        self.guard, self.log = guard, None

    def __call__(self, stage, system, user, schema):
        body = dict(model=MODEL, temperature=0, max_tokens=MAX_TOKENS, response_format=prompts.response_format(stage, schema),
                    messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
        self.guard.before_request()
        from error_classification.ESEC.multi_turn import rate_gate   # 2026-12-18: shared per-minute gate (no-op without RATE_GATE_FILE)
        rate_gate.wait()
        response = self.client.chat.completions.create(**body)
        usage = response.usage.model_dump() if hasattr(response.usage, 'model_dump') else {}
        self.guard.observe(getattr(response, 'id', None), usage)
        text = response.choices[0].message.content or ''
        self.log(dict(stage=stage, request=body, reply=text, finish=response.choices[0].finish_reason, usage=usage))
        if response.choices[0].finish_reason != 'stop':
            raise RuntimeError(f'{stage}: reply not finished ({response.choices[0].finish_reason})')
        return json.loads(text)


class FakeLLM:
    """Deterministic replies shaped like the real ones; exercises every branch without a network."""
    def __init__(self):
        self.log = None

    def __call__(self, stage, system, user, schema):
        data = json.loads(user)
        if stage == 'e4_questions':
            reply = {'facts': [{'fact_index': f['fact_index'], 'needed': True, 'in_passages': False, 'chunk_id': '',
                                'question': 'Dry run: ' + data['original_question']} for f in data['facts']]}
        elif stage == 'e12_questions':
            reply = {'parts': [{'part': 'Dry run part', 'status': 'missing', 'question': 'Dry run: ' + data['original_question']}]}
        elif stage.startswith('plan'):
            reply = {'parts': [{'part': 'Dry run part', 'answer_status': 'not_addressed', 'support_chunk_id': '',
                                'conflict': False, 'question': 'Dry run: ' + data['original_question']}]}
        elif stage == 'points':
            reply = {'points': [{'point': 'Dry run point', 'date_only': False, 'answer_status': 'missing',
                                 'passage_chunk_id': '', 'question': 'Dry run: ' + data['original_question']}],
                     'reference_says_unanswerable': False, 'answer_gives_content_for_unanswerable': False}
        else:
            entries = data.get('followups') or data.get('items') or []
            reply = {'verdicts': [{'index': f['index'], 'verdict': 'no', 'information': '', 'text_quote': '',
                                   'passage_quote': ''} for f in entries]}
        self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply), finish='stop', usage={}))
        return reply


# ------------------------------------------------------------------ RAG --------------------------------------------
class RealRAG:
    """The unchanged Dragon Ball RAG pieces (dragonball_probe.py): gte-large retrieval and the Llama-3-8B generator."""
    def __init__(self):
        sys.path.insert(0, str(PROBE_DIR))
        import dragonball_probe as probe
        self.probe, self.retriever, self.generator = probe, probe.Retriever(), probe.Generator()

    def retrieve(self, question, k):
        return [r['chunk_id'] for r in self.retriever.retrieve(question, k)]

    def retrieve_records(self, question, k):
        return [dict(chunk_id=r['chunk_id'], text=r['text']) for r in self.retriever.retrieve(question, k)]

    def answer_with_context(self, question, passages):
        return self.generator.generate(self.probe.render(question, passages))


class FakeRAG:
    def __init__(self, case):
        self.original = [c['chunk_id'] for c in case.get('retrieved_candidates') or []]

    def retrieve(self, question, k):
        return self.original[:k]

    def retrieve_records(self, question, k):
        return [dict(chunk_id=c, text='Dry run passage.') for c in self.original[:k]]

    def answer_with_context(self, question, passages):
        return 'Dry run answer.'


# ------------------------------------------------------------------ main -------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--rag', choices=('fake', 'real'), default='fake')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-usd', type=float, default=1.0)
    parser.add_argument('--add', action='store_true', help='Add mode (gold-free): never change the main label; add E4/E12/E13 the probes find.')
    parser.add_argument('--version', choices=('v7', 'v8'), default='v8', help='Gold-free version used with --add (default v8).')
    parser.add_argument('--cases', help='Comma-separated case IDs (default: the 50 development + practice cases).')
    args = parser.parse_args()

    split = json.loads(SPLIT.read_text())
    tuning = [str(c) for c in split['development'] + split['practice']]
    selected = args.cases.split(',') if args.cases else tuning
    outside = [c for c in selected if c not in tuning]
    if outside:
        parser.error('only development/practice cases may be used while the method is tuned: ' + ','.join(outside))
    ours = json.loads(OURS_V2.read_text())
    source = {str(json.loads(line)['query_id']): json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()}

    guard = allowance = None
    if args.mode == 'execute':
        args.rag = 'real'
        approval_path = HERE / 'approval.json'
        approval = json.loads(approval_path.read_text()) if approval_path.exists() else {}
        approved_cases = tuning if approval.get('cases') == 'all_development_practice' else approval.get('cases', [])
        if approval.get('status') != 'approved' or not set(selected) <= set(approved_cases) \
                or approval.get('model') != MODEL or not 0 < args.budget_usd <= float(approval.get('budget_usd', 0)):
            parser.error('approval.json must be status "approved", list these cases, the model, and a budget of at least --budget-usd')
        if not os.environ.get(KEY_ENV):
            parser.error(KEY_ENV + ' is not set; no paid request made')
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        allowance = check_openrouter_allowance(BASE_URL, os.environ[KEY_ENV], args.budget_usd)
        guard = SpendingGuard(args.budget_usd)

    args.output.mkdir(parents=True)
    gold_free = {'v7': method_v7, 'v8': method_v8}[args.version]
    summary = dict(version=gold_free.VERSION + '_add' if args.add else method.VERSION, mode=args.mode, rag=args.rag, model=MODEL if args.mode == 'execute' else 'fake',
                   ours_v2_source=str(OURS_V2.relative_to(ROOT)), cases={})
    if allowance:
        summary['allowance_check'] = allowance
    predictions = {}
    real_rag = None
    if args.rag == 'real':   # load the local models before any network block (model files come from the local cache)
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        real_rag = RealRAG()
        real_rag.probe.pipeline()
    llm = RealLLM(guard) if args.mode == 'execute' else FakeLLM()
    with ExitStack() as stack:
        if args.mode == 'dry-run':   # no outbound network in a dry run (the local RAG runs in-process)
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('Dry run: network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('Dry run: network denied')))
        for case_id in selected:
            case_dir = args.output / case_id
            case_dir.mkdir()
            calls = case_dir / 'calls.jsonl'
            llm.log = lambda row, calls=calls: calls.open('a').write(json.dumps(row, ensure_ascii=False) + '\n')
            case = build_case_input(source[case_id])
            main_label = ours[case_id]['primary']
            started = time.monotonic()
            try:
                rag = real_rag or FakeRAG(case)
                if real_rag:   # sanity check: the original question reproduces the saved original top 8
                    reproduced = rag.retrieve(case['original_question'], method.RETRIEVE_K)
                record = (gold_free.run_case(case, main_label, ours[case_id].get('labels'), llm, rag) if args.add
                          else method.run_case(case, main_label, llm, rag))
                if real_rag:
                    record['original_retrieval_reproduced'] = reproduced == [c['chunk_id'] for c in case['retrieved_candidates']]
            except Exception as error:   # stop at the first unexpected error; never retry
                summary['cases'][case_id] = dict(status='error', error=type(error).__name__, message=str(error)[:300])
                break
            record['seconds'] = round(time.monotonic() - started, 1)
            write(case_dir / 'decision.json', record)
            predictions[case_id] = dict(ours_v2=main_label, final=record['final'], test=record['test'],
                                        switched=record.get('switched', False), labels=record.get('labels'), added=record.get('added'))
            summary['cases'][case_id] = dict(status='done', test=record['test'], decision=record['decision'],
                                             reproduced=record.get('original_retrieval_reproduced'))
            print(case_id, main_label, '->', record['final'], '|', record['decision'][:110], flush=True)
    write(args.output / 'predictions.json', predictions)
    if guard:
        summary['spending'] = guard.snapshot()
    write(args.output / 'summary.json', summary)


if __name__ == '__main__':
    main()
