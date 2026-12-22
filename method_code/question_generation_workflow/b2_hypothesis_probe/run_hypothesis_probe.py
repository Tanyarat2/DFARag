"""Run B2-H (the user's hypothesis + expected-information-gain method) on Dragon Ball tuning cases.
Shares the model client, the local Dragon Ball RAG and the fake services with b2_label_pair_probe/run_pair_probe.py.

Modes:
  --mode dry-run  (default) no API call, no network; fake model replies. RAG fake, or --rag real (local GPU, free).
  --mode execute  real calls to openai/gpt-5.6-luna (key from JEV_API_KEY) and the real local RAG. Needs
                  question_generation_workflow/b2_hypothesis_probe/approval.json (status "approved", the cases, the model, a budget
                  of at least --budget-usd). One spending guard covers every call.
  --select eig|random|first   question selection (eig = the method; random/first = ablations).
  --candidate-mode reuse|every|once   when to call the model for new candidates (default: config.CANDIDATE_MODE).
All constants are in config.py.

Tuning cases only (development 10 + practice 40). ours_v2's labels are recorded but never steer the questions.
Human labels are never read. Outputs (refuses to overwrite): <case>/decision.json, <case>/calls.jsonl, summary.json.

Run from the project root, e.g.
  .venvs/ragchecker-official/bin/python -B question_generation_workflow/b2_hypothesis_probe/run_hypothesis_probe.py --output <scratch dir>
Then the U1 package (free):
  /usr/bin/python3.12 -B question_generation_workflow/b2_label_pair_probe/build_b2_packages.py --run question_generation_workflow/b2_hypothesis_probe/runs/<name> \
      --output question_generation_workflow/b2_hypothesis_probe/b2_packages/<name>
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
from b2_hypothesis_probe import method                                                       # noqa: E402
from b2_label_pair_probe.run_pair_probe import (FakeLLM, FakeRAG, RealLLM, RealRAG, KEY_ENV, MODEL, BASE_URL, OURS_V2,  # noqa: E402
                                       SOURCE, SPLIT, write)
from error_classification.evidence_staged_method.data.case_io import build_case_input  # noqa: E402


class FakeB2HLLM(FakeLLM):
    """Deterministic hypotheses/candidates replies; the judge reply comes from the shared FakeLLM (always "no")."""
    def __call__(self, stage, system, user, schema):
        if stage == 'need_context':   # mtrag_gen_v11
            from b2_hypothesis_probe.diagnostic_v11 import fake_reply as fake_v11
            reply = fake_v11(user)
            self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply),
                          finish='stop', usage={}))
            return reply
        if '[B2 diagnostic v5]' in system:
            from b2_hypothesis_probe.diagnostic_v5 import fake_reply
            reply = fake_reply(stage, user)
            self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply),
                          finish='stop', usage={}))
            return reply
        if stage == 'judge_gen':   # generation-only judge: always "no" (like the shared fake judge)
            n = len(json.loads(user)['answers'])
            reply = {'answers': [dict(index=i, gives_target='no', addresses_need='no', text_quote='') for i in range(n)],
                     'passages_state': 'no', 'passage_chunk_id': '', 'passage_quote': '', 'original_relation': 'n/a',
                     'original_quote': '', 'original_addresses_need': 'no', 'need_reason': 'Dry run.'}
            self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply), finish='stop', usage={}))
            return reply
        if stage == 'need_check':   # mtrag_gen_v2: a clear need quoted from the current message
            msg = json.loads(user)['current_message']
            reply = dict(need_status='clear', need='The user wants a direct answer to the current message.',
                         need_quote=msg, readings=[], question=f'Dry run need question about: {msg[:60]}')
            if '"act"' in json.dumps(schema):   # mtrag_gen_v4: the user's act; every 4th message is ambiguous (2 readings)
                reply['act'] = 'ask'
                if len(msg) % 4 == 0:
                    reply.update(need_status='ambiguous', readings=[
                        dict(reading='Dry run reading A', support_quote=msg[:20]),
                        dict(reading='Dry run reading B', support_quote=msg[-20:])])
            self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply), finish='stop', usage={}))
            return reply
        if stage == 'readings_judge':   # mtrag_gen_v4: which readings the original answer responds to
            n = len(json.loads(user)['readings'])
            reply = dict(readings=[dict(index=i, responds='no') for i in range(n)], original_quote='',
                         reason='Dry run.')
            self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply), finish='stop', usage={}))
            return reply
        if stage not in ('hypotheses', 'candidates', 'candidates_retry'):
            return super().__call__(stage, system, user, schema)
        data = json.loads(user)
        # Every 5th case (by question length) first proposes only the original question again, so the filter and the
        # one retry are exercised: on round 1 the retry recovers; on the 5th-of-5 cases the retry repeats it too (0 questions).
        repeat = data.get('original_question', '') + ''
        mod = len(repeat) % 5
        if stage.startswith('candidates') and len(data.get('already_asked', [])) == 0 and \
                ((mod == 0) or (mod == 1 and stage == 'candidates')):
            reply = {'candidates': [{'family': 'REQUIREMENT_COVERAGE', 'action': 'search', 'question': repeat,
                                     'target': 'Dry run target', 'target_ref': '', 'p_found': 0.5,
                                     'if_found': [{'label': 'E4', 'p': 0.1}]}]}
        elif stage == 'hypotheses':
            reply = {'requirements': [{'requirement': 'Dry run requirement', 'support_chunk_id': ''}],
                     'claims': [{'claim': 'Dry run claim', 'source_chunk_id': '', 'source_quote': ''}],
                     'probabilities': [{'label': lab, 'p': 0.5, 'reason': 'Dry run.'} for lab in ('E4', 'E12', 'E13')]}
        else:
            n, top8 = len(data.get('already_asked', [])), data.get('top8') or data.get('top20') or [{'chunk_id': ''}]
            ref = top8[n % len(top8)]['chunk_id']   # a new target each round, so the repeat filter lets it through
            reply = {'candidates': [{'family': fam, 'action': act, 'question': f'Dry run question {n} {i} about the original topic?',
                                     'target': 'Dry run target', 'target_ref': ref, 'p_found': 0.5,
                                     'if_found': [{'label': lab, 'p': 0.1}]}
                                    for i, (fam, act, lab) in enumerate((('REQUIREMENT_COVERAGE', 'search', 'E4'),
                                                                         ('NEED_ALIGNMENT', 'generator_top5', 'E12'),
                                                                         ('CLAIM_SOURCING', 'generator_top5', 'E13')))]}
            if 'checked by a separate step' in system:   # mtrag_gen_v2: two families, no pair
                reply = {'candidates': [dict(family=fam, action='generator_top5', target='Dry run target', target_ref=ref,
                                             question=f'Dry run question {n} {i} about the original topic?', p_found=0.5,
                                             if_found=[{'label': lab, 'p': 0.1}])
                                        for i, (fam, lab) in enumerate((('REQUIREMENT_COVERAGE', 'E12'),
                                                                        ('CLAIM_SOURCING', 'E13')))]}
            elif '"generator_pair"' in system:   # generation-only profile (mtrag_gen): its three families
                hist = bool(data.get('earlier_conversation'))
                reply = {'candidates': [dict(family=fam, action=act, question=f'Dry run question {n} {i} about the original topic?',
                                             question_in_conversation=f'And what about that one, case {n} {i}?' if act == 'generator_pair' else '',
                                             need='The user wants a direct answer.' if fam == 'NEED_ALIGNMENT' else '',
                                             target='Dry run target', target_ref=ref, p_found=0.5, if_found=[{'label': lab, 'p': 0.1}])
                                        for i, (fam, act, lab) in enumerate((
                                            ('REQUIREMENT_COVERAGE', 'generator_top5', 'E12'),
                                            ('CLAIM_SOURCING', 'generator_top5', 'E13'),
                                            ('NEED_ALIGNMENT', 'generator_pair' if hist else 'generator_top5', 'E14')))]}
        self.log(dict(stage=stage, request=dict(system=system, user=user), reply=json.dumps(reply), finish='stop', usage={}))
        return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--rag', choices=('fake', 'real'), default='fake')
    parser.add_argument('--select', choices=('eig', 'random', 'first'), default='eig')
    parser.add_argument('--candidate-mode', choices=('reuse', 'every', 'once'), default=method.C.CANDIDATE_MODE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-usd', type=float, default=1.0)
    parser.add_argument('--cases', help='Comma-separated case IDs (default: the 50 development + practice cases).')
    parser.add_argument('--workers', type=int, default=1, help='cases in parallel (RAG calls are serialized by a lock)')
    parser.add_argument('--all-cases', action='store_true',
                        help='All 235 Dragon Ball cases (user 2026-12-08: no split any more; full B2 run 2026-12-18). '
                             'Cases without a saved ours_v2 replay get main/labels None (recorded only, never steer questions).')
    args = parser.parse_args()

    split = json.loads(SPLIT.read_text())
    tuning = [str(c) for c in split['development'] + split['practice']]
    if args.all_cases:
        tuning = tuning + [str(c) for c in split['held_out']]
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
        approved_cases = tuning if approval.get('cases') in ('all_development_practice', 'all_235') else approval.get('cases', [])
        if approval.get('status') != 'approved' or not set(selected) <= set(approved_cases) \
                or approval.get('model') != MODEL or not 0 < args.budget_usd <= float(approval.get('budget_usd', 0)):
            parser.error('b2_hypothesis_probe/approval.json must be status "approved", list these cases, the model, and a budget of at least --budget-usd')
        if not os.environ.get(KEY_ENV):
            parser.error(KEY_ENV + ' is not set; no paid request made')
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        allowance = check_openrouter_allowance(BASE_URL, os.environ[KEY_ENV], args.budget_usd)
        guard = SpendingGuard(args.budget_usd)

    args.output.mkdir(parents=True)
    summary = dict(version=method.VERSION, select=args.select, candidate_mode=args.candidate_mode, mode=args.mode, rag=args.rag,
                   model=MODEL if args.mode == 'execute' else 'fake', ours_v2_source=str(OURS_V2.relative_to(ROOT)), cases={})
    if allowance:
        summary['allowance_check'] = allowance
    real_rag = None
    if args.rag == 'real':   # load the local models before any network block (model files come from the local cache)
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        real_rag = RealRAG()
        real_rag.probe.pipeline()
    llm = RealLLM(guard) if args.mode == 'execute' else FakeB2HLLM()
    with ExitStack() as stack:
        if args.mode == 'dry-run':   # no outbound network in a dry run (the local RAG runs in-process)
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('Dry run: network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('Dry run: network denied')))
        import threading
        from concurrent.futures import ThreadPoolExecutor
        rag_lock, out_lock = threading.Lock(), threading.Lock()

        class Locked:   # --workers: the one GPU RAG answers one probe at a time; model calls run in parallel
            def __init__(self, inner):
                self._inner = inner
            def __getattr__(self, name):
                attr = getattr(self._inner, name)
                if not callable(attr):
                    return attr
                def call(*a, **k):
                    with rag_lock:
                        return attr(*a, **k)
                return call

        shared_rag = Locked(real_rag) if real_rag else None

        class LockedGuard:   # one spending guard shared by all workers
            def __init__(self, inner):
                self._inner = inner
            def before_request(self):
                with out_lock:
                    return self._inner.before_request()
            def observe(self, *a):
                with out_lock:
                    return self._inner.observe(*a)

        worker_guard = LockedGuard(guard) if guard else None

        def one(case_id):
            case_dir = args.output / case_id
            case_dir.mkdir()
            calls = case_dir / 'calls.jsonl'
            case_llm = (RealLLM(worker_guard) if args.mode == 'execute' else FakeB2HLLM()) if args.workers > 1 else llm
            case_llm.log = lambda row, calls=calls: calls.open('a').write(json.dumps(row, ensure_ascii=False) + '\n')
            case = build_case_input(source[case_id])
            started = time.monotonic()
            rag = shared_rag or FakeRAG(case)
            reproduced = None
            if real_rag:   # sanity check: the original question reproduces the saved original top 8
                reproduced = rag.retrieve(case['original_question'], method.RETRIEVE_K)
            record = method.run_case(case, (ours.get(case_id) or {}).get('primary'), (ours.get(case_id) or {}).get('labels'), case_llm, rag,
                                     select=args.select, seed=int(case_id), candidate_mode=args.candidate_mode)
            if real_rag:
                record['original_retrieval_reproduced'] = reproduced == [c['chunk_id'] for c in case['retrieved_candidates']]
            record['seconds'] = round(time.monotonic() - started, 1)
            return record

        stop = threading.Event()

        def guarded(case_id):
            if stop.is_set():
                return case_id, None, None
            try:
                return case_id, one(case_id), None
            except Exception as error:   # never retry; stop starting new cases
                stop.set()
                return case_id, None, error

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for case_id, record, error in pool.map(guarded, selected):
                if error is not None:
                    summary['cases'][case_id] = dict(status='error', error=type(error).__name__, message=str(error)[:300])
                    continue
                if record is None:
                    continue
                case_dir = args.output / case_id
                write(case_dir / 'decision.json', record)
                summary['cases'][case_id] = dict(status='done', questions=record['questions'], stop=record['stop'],
                                                 filtered=record['filtered'], retries=record['retries'],
                                                 candidate_calls=len(record['candidate_calls']),
                                                 eig_refreshes=record['eig_refreshes'],
                                                 found=sum(r['outcome'] == 'found' for r in record['rounds']),
                                                 entropy_up=sum(r['entropy_after'] > r['entropy_before'] for r in record['rounds']),
                                                 negative_eig=sum(c.get('eig') is not None and c['eig'] < 0
                                                                  for r in record['rounds'] for c in r['candidates']),
                                                 search_not_found={k: sum(r.get('not_found_kind') == k for r in record['rounds'])
                                                                   for k in ('no_new_passage', 'new_passages_unsupported')},
                                                 reproduced=record.get('original_retrieval_reproduced'))
                print(case_id, '|', record['decision'][:110], flush=True)
    done = {c: r for c, r in summary['cases'].items() if r['status'] == 'done'}
    stops = {}
    for r in done.values():
        stops[r['stop']] = stops.get(r['stop'], 0) + 1
    summary['totals'] = dict(
        cases=len(done), questions=sum(r['questions'] for r in done.values()),
        avg_questions=round(sum(r['questions'] for r in done.values()) / max(1, len(done)), 2),
        zero_question_cases=sorted(c for c, r in done.items() if r['questions'] == 0),
        stops=stops,
        filtered={k: sum(r['filtered'][k] for r in done.values()) for k in method.FILTER_KEYS},
        candidate_calls=sum(r['candidate_calls'] for r in done.values()),
        eig_refreshes=sum(len(r['eig_refreshes']) for r in done.values()),
        eig_refreshes_recovered=sum(x['recovered'] for r in done.values() for x in r['eig_refreshes']),
        found=sum(r['found'] for r in done.values()),
        entropy_up_rounds=sum(r['entropy_up'] for r in done.values()),
        negative_eig_candidates=sum(r['negative_eig'] for r in done.values()),
        retries=sum(len(r['retries']) for r in done.values()),
        search_not_found={k: sum(r['search_not_found'][k] for r in done.values())
                          for k in ('no_new_passage', 'new_passages_unsupported')},
        retries_recovered=sum(x['recovered'] for r in done.values() for x in r['retries']))
    if guard:
        summary['spending'] = guard.snapshot()
    write(args.output / 'summary.json', summary)
    t = summary['totals']
    print(f"cases {t['cases']} | questions {t['questions']} (avg {t['avg_questions']}) | 0-question cases "
          f"{len(t['zero_question_cases'])} {t['zero_question_cases']} | filtered {t['filtered']} | retries {t['retries']} "
          f"(recovered {t['retries_recovered']}) | candidate calls {t['candidate_calls']} | low-EIG refreshes "
          f"{t['eig_refreshes']} (recovered {t['eig_refreshes_recovered']}) | found {t['found']} | "
          f"entropy up {t['entropy_up_rounds']} | negative EIG {t['negative_eig_candidates']} | search not found {t['search_not_found']} | stops {t['stops']}")


if __name__ == '__main__':
    main()
