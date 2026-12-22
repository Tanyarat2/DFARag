"""Run B2-H on mtRAG failed turns (Raptor, HippoRag, Vector, SelfRAG) through mtrag_probe_v1 files.

Current evaluated profile: mtrag_gen_v8 (generator only, same five passages).
Later ambiguity extension: mtrag_gen_v10 (inherits v8, not v9).
Load project run settings with --config conf/question_generation.yaml; explicit
CLI flags win. Without --config, historical CLI defaults are retained.

Same method as Dragon Ball (method.case_steps), with the mtRAG profile (profiles.MTRAG): top 20, labels E4-E16
without E1-E3, no CHUNK_INTEGRITY family, HISTORY_RESOLUTION on turns with an earlier conversation, the earlier
conversation the generator saw (earlier answers shortened). Gold-free: profiles.mtrag_view reads only question,
answer, retrieved ids/texts, the generator's passages and generation_history.

Rounds: every active turn proposes its next probe; the probes of one round go to the runner together (one
requests file, one runner call); the replies go back to each turn's method; repeat until every turn stops (at most 6
probes per turn). Each probe is independent on the RAG side. Normal probes have history "none";
the history member of a need pair uses "original". New follow-up replies are not appended to RAG history:
  search          -> mode "search", top_k 20           (new passages = ids not in the turn's original top 20)
  generator_top5  -> mode "generate_on_original" with the turn's 5 original passages
Backends:
  --backend fake    no RAG, no GPU: search returns the original top 20 with two passages of another turn first;
                    generate returns a fixed text. Writes real-shaped responses (validated like real ones).
  --backend runner  the real system on this machine's GPU (free): Raptor full pipeline
                    (rag/mtrag_rag/probe_runner/run_raptor_probe.sh); HippoRag / SelfRAG generator + search (history none),
                    Vector generator only (run_generator_probe.sh; Vector needs --profile mtrag_gen).
Model:
  --mode dry-run    fake model replies (FakeB2HLLM), network blocked in this process. Free.
  --mode execute    openai/gpt-5.6-luna via OpenRouter (JEV_API_KEY); needs b2_hypothesis_probe/approval_mtrag.json
                    (status "approved", rag, model, budget_usd >= --budget-usd, cases "all" or a list).
Outputs (refuses to overwrite --output): <case>/decision.json, <case>/calls.jsonl, round_<k>/{requests,responses}.jsonl
(+ runner work folder), requests.jsonl + responses.jsonl (all rounds; input of mtrag_probe_io/to_b2_packets.py),
summary.json.

  .venvs/ragchecker-official/bin/python -B question_generation_workflow/b2_hypothesis_probe/run_mtrag.py --rag Raptor \
      --output <scratch>/raptor_dry                       # free: fake model, fake RAG
  ... --backend runner --cases <id,id>                    # free: fake model, real Raptor on the GPU
Then (free):
  .venvs/ragchecker-official/bin/python -B question_generation_workflow/mtrag_probe_io/to_b2_packets.py \
      --requests <out>/requests.jsonl --responses <out>/responses.jsonl --data Failure_data/Raptor.jsonl \
      --method b2h --output <out>/b2_packets.json
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent), str(HERE.parent / 'mtrag_probe_io')]
from b2_hypothesis_probe import method                                            # noqa: E402
from b2_hypothesis_probe.profiles import MTRAG, PROFILES, HISTORY_FAMILY, mtrag_view  # noqa: E402
from b2_hypothesis_probe.run_hypothesis_probe import FakeB2HLLM                   # noqa: E402
from b2_label_pair_probe.run_pair_probe import RealLLM, KEY_ENV, MODEL, BASE_URL, write  # noqa: E402
from b2_label_pair_probe import run_pair_probe as _pair                            # noqa: E402


class ModelLLM(RealLLM):
    """RealLLM with another model / reasoning effort / output limit (opt-in --model, 2026-12-17: B2 QG with the
    teammate's B1 models). Same prompts, schema, temperature 0 and checks; only the request fields below change."""
    def __init__(self, guard, model, effort=None, max_tokens=None):
        super().__init__(guard)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def __call__(self, stage, system, user, schema):
        # Same as RealLLM.__call__ (b2_label_pair_probe/run_pair_probe.py); only model / max_tokens / reasoning_effort differ.
        body = dict(model=self.model, temperature=0, max_tokens=self.max_tokens or _pair.MAX_TOKENS,
                    response_format=_pair.prompts.response_format(stage, schema),
                    messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
        if self.effort:
            body['reasoning_effort'] = self.effort
        self.guard.before_request()
        # 2026-12-17: wait and resend on HTTP 429 (new OpenRouter account: 20 requests/min for gpt-6-luna). A refused
        # request is not answered and not billed; the request body is unchanged.
        import openai
        from error_classification.ESEC.multi_turn import rate_gate
        for attempt in range(15):
            rate_gate.wait()           # no-op unless RATE_GATE_FILE is set
            try:
                response = self.client.chat.completions.create(**body)
                break
            except openai.RateLimitError:
                if attempt == 14:
                    raise
                time.sleep(min(60, 10 * (attempt + 1)))
        usage = response.usage.model_dump() if hasattr(response.usage, 'model_dump') else {}
        self.guard.observe(getattr(response, 'id', None), usage)
        text = response.choices[0].message.content or ''
        self.log(dict(stage=stage, request=body, reply=text, finish=response.choices[0].finish_reason, usage=usage,
                      served_model=getattr(response, 'model', None)))
        if response.choices[0].finish_reason != 'stop':
            raise RuntimeError(f'{stage}: reply not finished ({response.choices[0].finish_reason})')
        return json.loads(text)
import validate as V                                                               # noqa: E402

RAGS = ('Raptor', 'HippoRag', 'Vector', 'SelfRAG')
METHOD = 'b2h'
GENERATOR_RUNNER = ROOT / 'rag/mtrag_rag/probe_runner/run_generator_probe.sh'   # generate_on_original only
RUNNERS = {'Raptor': ROOT / 'rag/mtrag_rag/probe_runner/run_raptor_probe.sh',
           'HippoRag': GENERATOR_RUNNER, 'Vector': GENERATOR_RUNNER, 'SelfRAG': GENERATOR_RUNNER}
APPROVAL = HERE / 'approval_mtrag.json'
# probe purpose for the U1/MESEC packet (from action + family; never a label)
PURPOSE = {('search', 'HISTORY_RESOLUTION'): 'reference_explicit',
           ('generator_top5', 'CLAIM_SOURCING'): 'evidence_verification',
           ('generator_top5', 'TEMPORAL_CHECK'): 'evidence_verification',
           ('generator_top5', 'NUMERIC_CHECK'): 'evidence_verification',
           ('generator_top5', 'HISTORY_RESOLUTION'): 'reference_explicit'}   # mtrag_gen: the need written out


def purpose(action, family):
    if action == 'generator_history':   # mtrag_gen: same 5 passages + the original conversation
        return 'reference_history'
    return PURPOSE.get((action, family), 'direct_retrieval' if action == 'search' else 'answer_coverage')


def request_for(rag, view, probe, probe_no, round_no, based_on, family, profile=MTRAG):
    req = dict(format_version=V.VERSION, request_id=f"{view['case_id']}:p{probe_no}", case_id=view['case_id'], rag=rag,
               probe_no=probe_no, mode='search' if probe['action'] == 'search' else 'generate_on_original',
               question=probe['question'].strip(),
               history='original' if probe['action'] == 'generator_history' else 'none', method=METHOD,
               round=round_no, based_on=list(based_on), purpose=purpose(probe['action'], family))
    if req['mode'] == 'search':
        req['top_k'] = profile.retrieve_k
    else:
        req['passage_ids'] = [p['chunk_id'] for p in view['top5']]
    return req


def raw_reply(resp):
    """mtrag_probe_v1 response -> the method's raw reply (method.call_rag shape)."""
    if resp is None or resp.get('status') != 'ok':
        return method.PROBE_ERROR
    if resp['mode'] == 'search':
        return [dict(chunk_id=r['id'], text=r['text']) for r in sorted(resp.get('retrieved') or [], key=lambda r: r['rank'])]
    return resp.get('answer') or ''


class FakeRunner:
    """Real-shaped responses without a RAG: search = two passages of another turn, then the original top 20."""
    def __init__(self, views):
        self.views = views
        ids = sorted(views)
        self.other = {c: views[ids[(i + 1) % len(ids)]]['top8'][:2] for i, c in enumerate(ids)}

    def run(self, round_dir, requests, earlier):
        info = dict(rag_commit='FAKE-dry-run', retriever='fake', reranker='fake', generator_model='fake',
                    decoding={}, timestamp='2026-12-09T00:00:00+00:00', differences='fake backend (dry run)')
        out = []
        for r in requests:
            v = self.views[r['case_id']]
            resp = dict(format_version=V.VERSION, request_id=r['request_id'], case_id=r['case_id'], rag=r['rag'],
                        mode=r['mode'], status='ok', error=None, run_info=info)
            if r['mode'] == 'search':
                top = [p for p in self.other[r['case_id']] if p['chunk_id'] not in {q['chunk_id'] for q in v['top8']}]
                top = (top + v['top8'])[:r['top_k']]
                resp.update(query_sent=r['question'],
                            retrieved=[dict(id=p['chunk_id'], text=p['text'], rank=i, score=None) for i, p in enumerate(top, 1)],
                            selected=[dict(id=p['chunk_id'], text=p['text'], rank=i) for i, p in enumerate(top[:5], 1)])
            else:
                resp.update(answer='Dry run answer from the fake backend.',
                            generator_messages=[dict(role='user', content=r['question'])])
            out.append(resp)
        return out


class ScriptRunner:
    """The real RAG on this machine: one runner call per round (its own work folder and responses file)."""
    def __init__(self, rag, data):
        if rag not in RUNNERS:
            raise SystemExit(f'no runner for {rag} yet (only {", ".join(RUNNERS)}); use --backend fake')
        self.script, self.data = RUNNERS[rag], data

    def run(self, round_dir, requests, earlier):
        """requests: this round; earlier: (requests, responses) of the earlier rounds. The runner gets the growing
        requests file (so based_on can be checked) and skips the requests answered before (--done)."""
        req_file, resp_file = round_dir / 'requests_all.jsonl', round_dir / 'runner_responses.jsonl'
        done_file = round_dir / 'responses_before.jsonl'
        jsonl_write(req_file, earlier[0] + requests)
        jsonl_write(done_file, earlier[1])
        # Opt-in (2026-12-17, parallel QG jobs share one GPU): B2_GPU_LOCK=<file> runs the runner under flock.
        lock = ['flock', os.environ['B2_GPU_LOCK']] if os.environ.get('B2_GPU_LOCK') else []
        with open(round_dir / 'runner.log', 'w') as log:
            done = subprocess.run([*lock, 'bash', str(self.script),str(round_dir / 'work'), str(resp_file),
                                   '--requests', str(req_file), '--data', str(self.data), '--done', str(done_file)],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise RuntimeError(f'runner failed (exit {done.returncode}); see {round_dir / "runner.log"}')
        return [json.loads(l) for l in resp_file.read_text(encoding='utf-8').split('\n') if l.strip()]


def jsonl_write(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def parse_args(argv=None):
    """Explicit CLI flags override YAML values; legacy calls keep their defaults."""
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path)
    config_path = pre.parse_known_args(argv)[0].config
    config_args = []
    if config_path:
        from b2_hypothesis_probe.run_config import arguments
        try:
            config_args = arguments(config_path, ROOT)
        except (OSError, ValueError, ImportError) as error:
            pre.error(f'{config_path}: {error}')
        except Exception as error:
            # PyYAML is optional for legacy CLI calls, so its error class is not
            # imported at module load time.
            if type(error).__module__.startswith('yaml'):
                pre.error(f'{config_path}: {error}')
            raise
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, help='YAML run settings; explicit CLI flags win (conf/question_generation.yaml)')
    ap.add_argument('--rag', choices=RAGS, required=True)
    ap.add_argument('--profile', choices=tuple(k for k in PROFILES if k != 'dragonball'), default='mtrag',
                    help='mtrag = run r1 (search + generator, history none); mtrag_gen = generation stage only '
                         '(generator over the same 5 passages, with or without the original conversation)')
    ap.add_argument('--data', type=Path, help='default: Failure_data/<rag>.jsonl')
    ap.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    ap.add_argument('--backend', choices=('fake', 'runner'), default='fake')
    ap.add_argument('--select', choices=('eig', 'random', 'first'), default='eig')
    ap.add_argument('--candidate-mode', choices=('reuse', 'every', 'once'), default=method.C.CANDIDATE_MODE)
    ap.add_argument('--cases', help='comma-separated case_ids (default: every turn in the data file)')
    ap.add_argument('--replay', type=Path, nargs='+', help='saved runs: a model call identical to a saved one of the same '
                    'case reuses its reply (diagnostic_v10.ReplayLLM); other calls are live')
    ap.add_argument('--limit', type=int, help='only the first N turns (after --cases)')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--budget-usd', type=float, default=1.0)
    ap.add_argument('--model', default=MODEL, help=f'QG model (default {MODEL}; opt-in, e.g. openai/gpt-6-luna)')
    ap.add_argument('--reasoning-effort', choices=('low', 'medium', 'high'), help='sent with every QG call (default: not sent)')
    ap.add_argument('--max-tokens', type=int, help='output limit per QG call (default: run_pair_probe.MAX_TOKENS)')
    ap.add_argument('--max-questions', type=int, choices=range(1, method.C.MAX_QUESTIONS + 1), default=method.C.MAX_QUESTIONS,
                    help='generator-call budget per case; each half of a pair counts separately (maximum 6)')
    args = ap.parse_args(config_args + argv)
    if args.limit is not None and args.limit < 1:
        ap.error('--limit must be positive')
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        ap.error('--budget-usd must be finite and positive')
    if args.cases is not None:
        ids = [c.strip() for c in args.cases.split(',')]
        if any(not c for c in ids) or len(ids) != len(set(ids)):
            ap.error('--cases must contain distinct, nonempty case IDs')
        args.cases = ','.join(ids)
    return args


def main():
    args = parse_args()
    # Keep data-selection/approval errors under the same argparse interface.
    ap = argparse.ArgumentParser(prog=Path(__file__).name)
    args.output = args.output.resolve()   # the runner scripts change directory: a relative path broke r1 (2026-12-11)

    data = args.data or ROOT / f'dataset/Failure_data/{args.rag}.jsonl'   # RAG_N (main mtRAG data since 2026-12-10)
    if args.backend == 'runner' and args.rag == 'Vector' and not args.profile.startswith('mtrag_gen'):
        raise SystemExit('Vector has a generator-only runner (search needs an OpenAI key): use --profile mtrag_gen')
    rows = [json.loads(l) for l in data.read_text(encoding='utf-8').split('\n') if l.strip()]
    if any(not r['case_id'].startswith(args.rag + ':') for r in rows):
        ap.error(f'{data} is not a {args.rag} file')
    views = {r['case_id']: mtrag_view(r, PROFILES[args.profile]) for r in rows}
    selected = args.cases.split(',') if args.cases else list(views)
    unknown = [c for c in selected if c not in views]
    if unknown:
        ap.error('unknown case_id: ' + ','.join(unknown))
    selected = selected[:args.limit] if args.limit else selected

    guard = allowance = None
    if args.mode == 'execute':
        approval = json.loads(APPROVAL.read_text()) if APPROVAL.exists() else {}
        approved = list(views) if approval.get('cases') == 'all' else approval.get('cases', [])
        if approval.get('status') != 'approved' or approval.get('rag') != args.rag or approval.get('model') != args.model \
                or not set(selected) <= set(approved) or not 0 < args.budget_usd <= float(approval.get('budget_usd', 0)) \
                or approval.get('profile', 'mtrag') != args.profile:
            ap.error(f'{APPROVAL.name} must be status "approved" with this rag, profile, the model, these cases and a '
                     'budget >= --budget-usd')
        if not os.environ.get(KEY_ENV):
            ap.error(KEY_ENV + ' is not set; no paid request made')
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        allowance = check_openrouter_allowance(BASE_URL, os.environ[KEY_ENV], args.budget_usd)
        guard = SpendingGuard(args.budget_usd)

    args.output.mkdir(parents=True)
    backend = FakeRunner(views) if args.backend == 'fake' else ScriptRunner(args.rag, data)
    custom = args.model != MODEL or args.reasoning_effort or args.max_tokens
    llm = ((ModelLLM(guard, args.model, args.reasoning_effort, args.max_tokens) if custom else RealLLM(guard))
           if args.mode == 'execute' else FakeB2HLLM())
    if args.replay:
        from b2_hypothesis_probe.diagnostic_v10 import ReplayLLM
        folders = {c: next((r.resolve() / c for r in args.replay if (r / c / 'calls.jsonl').exists()), None) for c in selected}
        if None in folders.values():
            ap.error('no saved calls for ' + ', '.join(c for c, f in folders.items() if not f))
        llm = ReplayLLM.load(llm, folders)
    profile = PROFILES[args.profile]
    summary = dict(version=method.VERSION, profile=profile.name, rag=args.rag, data=str(data), select=args.select,
                   candidate_mode=args.candidate_mode, mode=args.mode, backend=args.backend,
                   model=args.model if args.mode == 'execute' else 'fake',
                   reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens or _pair.MAX_TOKENS, max_questions=args.max_questions, cases={}, rounds=[])
    if args.config:
        summary['run_config'] = dict(path=str(args.config.resolve()),
                                   sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
    if allowance:
        summary['allowance_check'] = allowance
    all_requests, all_responses = [], []
    steps, pending, asked, families, started = {}, {}, {}, {}, {}

    def use_log(case_id):
        calls = args.output / case_id / 'calls.jsonl'
        if args.replay:
            llm.case = case_id
        def log_call(row):
            with calls.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        llm.log = log_call

    def finish(case_id, record=None, error=None):
        pending.pop(case_id, None)
        if error is not None:
            summary['cases'][case_id] = dict(status='error', error=type(error).__name__, message=str(error)[:300])
            return
        record.update(requests=asked[case_id], seconds=round(time.monotonic() - started[case_id], 1))
        write(args.output / case_id / 'decision.json', record)
        summary['cases'][case_id] = dict(status='done', questions=record['questions'], stop=record['stop'],
                                         found=sum(r['outcome'] == 'found' for r in record['rounds']),
                                         errors=sum(r['outcome'] == 'error' for r in record['rounds']),
                                         families=[r['family'] for r in record['rounds']],
                                         actions=[r['action'] for r in record['rounds']],
                                         candidate_calls=len(record['candidate_calls']))
        print(case_id, '|', record['decision'][:100], flush=True)

    def advance(case_id, reply=None, first=False):
        """Run the case's method until its next probe (or its end). Model calls happen here."""
        use_log(case_id)
        try:
            probe = next(steps[case_id]) if first else steps[case_id].send(reply)
        except StopIteration as done:
            finish(case_id, done.value)
            return
        except Exception as error:   # model/schema error: this case stops; a spending error stops the run
            finish(case_id, error=error)
            if 'Spending' in type(error).__name__:
                raise
            return
        pending[case_id] = probe

    with ExitStack() as stack:
        if args.mode == 'dry-run':   # no outbound network from this process (the runner is a separate local process)
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('Dry run: network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('Dry run: network denied')))
        try:
            for case_id in selected:
                (args.output / case_id).mkdir()
                started[case_id], asked[case_id] = time.monotonic(), []
                steps[case_id] = method.case_steps(views[case_id], llm, select=args.select, seed=len(steps),
                                                   max_questions=args.max_questions,
                                                   candidate_mode=args.candidate_mode, profile=profile)
                advance(case_id, first=True)
            round_no = 0
            while pending:
                round_no += 1
                round_dir = args.output / f'round_{round_no}'
                round_dir.mkdir()
                requests = []
                for case_id, probe in pending.items():
                    req = request_for(args.rag, views[case_id], probe, len(asked[case_id]) + 1, round_no,
                                      asked[case_id], probe['family'], profile)
                    requests.append(req)
                upto = all_requests + requests   # checked as the growing file (based_on points to earlier rounds)
                errors = V.check_requests(list(enumerate(upto, 1)), V.load_data(data))
                if errors:
                    raise SystemExit('invalid requests (method bug):\n' + '\n'.join(errors))
                jsonl_write(round_dir / 'requests.jsonl', requests)
                t0 = time.monotonic()
                responses = backend.run(round_dir, requests, (all_requests, all_responses))
                errors = V.check_responses(list(enumerate(responses, 1)), list(enumerate(requests, 1)))
                missing = {r['request_id'] for r in requests} - {r['request_id'] for r in responses}
                errors += [f'no response for {m}' for m in sorted(missing)]
                if errors:
                    raise SystemExit('invalid responses:\n' + '\n'.join(errors))
                jsonl_write(round_dir / 'responses.jsonl', responses)
                all_requests += requests
                all_responses += responses
                by_id = {r['request_id']: r for r in responses}
                summary['rounds'].append(dict(round=round_no, probes=len(requests),
                                              errors=sum(r.get('status') != 'ok' for r in responses),
                                              rag_seconds=round(time.monotonic() - t0, 1)))
                print(f'== round {round_no}: {len(requests)} probes, RAG {summary["rounds"][-1]["rag_seconds"]}s', flush=True)
                for req in requests:
                    asked[req['case_id']].append(req['request_id'])
                    advance(req['case_id'], raw_reply(by_id.get(req['request_id'])))
        finally:
            jsonl_write(args.output / 'requests.jsonl', all_requests)
            jsonl_write(args.output / 'responses.jsonl', all_responses)
            done = {c: r for c, r in summary['cases'].items() if r['status'] == 'done'}
            stops, fams, acts = {}, {}, {}
            for r in done.values():
                stops[r['stop']] = stops.get(r['stop'], 0) + 1
                for f in r['families']:
                    fams[f] = fams.get(f, 0) + 1
                for a in r['actions']:
                    acts[a] = acts.get(a, 0) + 1
            summary['totals'] = dict(cases=len(done), errors=len(summary['cases']) - len(done),
                                     questions=sum(r['questions'] for r in done.values()),
                                     avg_questions=round(sum(r['questions'] for r in done.values()) / max(1, len(done)), 2),
                                     zero_question_cases=sorted(c for c, r in done.items() if r['questions'] == 0),
                                     found=sum(r['found'] for r in done.values()),
                                     probe_errors=sum(r['errors'] for r in done.values()),
                                     families=fams, actions=acts, stops=stops,
                                     history_resolution_questions=fams.get(HISTORY_FAMILY, 0),
                                     history_probes=acts.get('generator_history', 0))
            if args.replay:
                summary['replay'] = dict(runs=[str(r) for r in args.replay], reused_calls=llm.reused)
            if guard:
                summary['spending'] = guard.snapshot()
            write(args.output / 'summary.json', summary)
    t = summary['totals']
    print(f"cases {t['cases']} (errors {t['errors']}) | questions {t['questions']} (avg {t['avg_questions']}) | found "
          f"{t['found']} | probe errors {t['probe_errors']} | families {t['families']} | actions {t['actions']} | stops {t['stops']}")


if __name__ == '__main__':
    main()
