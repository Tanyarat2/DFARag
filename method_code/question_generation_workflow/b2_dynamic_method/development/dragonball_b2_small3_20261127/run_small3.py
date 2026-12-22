"""Steps 3-5: B2 dynamic questions + U1 classification of B0, B0+B1 and B0+B2 for the 3 Dragon Ball cases.

Per case:
  1. Module A (gold-blind analysis of the clean projection: question, answer, 8 retrieved passages).
  2. B2: up to 3 diagnostic questions, each reviewed, asked to the Dragon Ball RAG in a fresh session,
     reviewed again, with adaptive stopping (module_b/dynamic.py via integration/dynamic_workflow.py).
  3. U1 classification of the ORIGINAL answer for B0, B0+B1 and B0+B2 with one identical classifier
     configuration (integration/unified_classification.py). B0 is frozen once and shared by all three.

Modes:
  --mode dry-run  (default) No API call. Fake AI replies built from each real case; RAG fake by default,
                  or the real local Dragon Ball RAG with --rag real (GPU/CPU, free).
  --mode execute  Real calls to luna (openai/gpt-5.6-luna) through OpenRouter, key from JEV_API_KEY.
                  Requires approval.json (status "approved"), inputs/b1_recomputed/ (see recompute_b1_coverage.py)
                  and one shared spending guard for every call (Module A, questions, reviews, classifier).
                  The guard stops before the next request once the budget is reached or a reply lacks its cost;
                  one in-flight request can still exceed it (it is not a provider-side cap).

Outputs go to --output (refuses to overwrite): per case B0/B1/B2 results, and predictions_by_query_<B0|B1|B2>.json.
Human labels are never read here.

Run from the project root, e.g.
  .venvs/ragchecker-official/bin/python -B question_generation_workflow/b2_dynamic_method/development/dragonball_b2_small3_20261127/run_small3.py \
      --output question_generation_workflow/b2_dynamic_method/development/dragonball_b2_small3_20261127/dry_run/fake_rag
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
KH = OUT.parents[1]
ROOT = KH.parents[1]
sys.path[:0] = [str(KH), str(ROOT), str(OUT)]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

from module_a import analyzer as a
from module_a.normalize import complete_reply
from module_a.retry import retry_request
from module_b.contracts import Original, Settings, active
from module_b.dynamic import SyntheticB2, Owner
from integration.classifier_routing import ClassifierExperiment, DatasetFinalMapper, ReviewCapture
from integration.condition_evidence import FrozenBase, base_projection
from integration.dynamic_probe import ProbeConfig, ProbeEvidence, ProbeExecutor, RetrievalGenerationBackend
from integration.dynamic_review import DiagnosticReviewer
from integration.dynamic_workflow import execute_dynamic
from integration.unified_classification import UnifiedClassifierRouter
from error_classification.ESEC import engine_lock

# The classifier is the locked ESEC engine v2 (old name ours_v2; same options and code as the held-out run).
# It is never tuned here. CLASSIFIER_VERSION keeps the old name so saved U1 runs (summary.json) still match.
CLASSIFIER_VERSION = 'ours_v2'
OURS = engine_lock.locked_options(CLASSIFIER_VERSION)

SETTINGS = json.loads((Path(__file__).resolve().parents[4] / 'conf/runs/dragonball_b2_small3.json').read_text())
MODEL = SETTINGS['model']
BASE_URL = SETTINGS['api_base_url']
KEY_ENV = SETTINGS['api_key_env']
DRY_MODEL = SETTINGS['dry_run']['model']
DRY_URL = SETTINGS['dry_run']['api_base_url']
CASES = tuple(SETTINGS['cases'])
TARGET_TEXT = 'Locate evidence that answers the original question.'
TARGET = a.stable_id('target', [['F1'], TARGET_TEXT])


def experiment(model, url):
    flags = {k: v for k, v in OURS.items() if k not in ('max_passes', 'max_failures')}
    profile = dict(engine='staged', model=model, api_base_url=url, selection='selected', max_passes=OURS['max_passes'],
                   max_failures=OURS['max_failures'], multiturn=False, temperature_policy='send', native_method='b0',
                   staged_flags=flags)
    return dict(experiment_id='U1:dragonball-small3-20261127', single_turn=profile,
                multi_turn=dict(profile, multiturn=True, multiturn_claim_batch_size=4, staged_flags={}))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


# ---------------------------------------------------------------- dry-run fakes (no API) ------------------------
def phrase(question):
    """A short phrase copied verbatim from the question, so fake origins are grounded in q0."""
    words = question.rstrip('?').split()
    return ' '.join(words[-3:]) if len(words) >= 3 else question.rstrip('?')


def fake_unknowns(trace):
    """One declared unknown per missing trace piece, as Module A requires (analyzer.validate_output)."""
    items = []
    for missing, kind, scope, text in [(trace['q_ret'] is None, 'retrieval_query', 'retrieval', 'The retrieval query is not recorded.'),
                                       (trace['C0'] is None, 'generator_context', 'generator_context',
                                        'The exact generator input is not recorded.'),
                                       (trace['H'] is None, 'history', 'original_interaction', 'Conversation history is not recorded.'),
                                       (trace['r0_status'] != 'recorded', 'retrieval', 'retrieval', 'Initial retrieval is not recorded.')]:
        if missing:
            items.append(dict(id=a.stable_id('unknown', [kind, a.normalized(text)]), kind=kind, description=text,
                              scope=scope, uncertainty='unresolved', evidence_refs=[]))
    return items


def fake_module_a(trace):
    hypotheses = [dict(family=f, state='open', reason='Dry run: not assessed.', scope='original_interaction',
                       uncertainty='unresolved', evidence_refs=[]) for f in ('F1', 'F2', 'F3')]
    target = dict(id=TARGET, description=TARGET_TEXT, origin_refs=['F1'], reason='Dry run placeholder target.',
                  scope='retrieval', uncertainty='unresolved', evidence_refs=[])
    return dict(required_aspects=[], answer_claims=[], reference_ambiguity=[], hypotheses=hypotheses, unknowns=fake_unknowns(trace),
                diagnostic_targets=[target],
                probe_recommendation=dict(decision='uncertain', reason='Dry run.', unresolved_target_ids=[TARGET],
                                          uncertainty_refs=[], evidence_refs=[]))


PREDICTIONS = {'F1': 'A different search surfaces evidence missing from the original passages.',
               'F2': 'Clarifying the request changes which evidence is returned.',
               'F3': 'Relevant evidence is available but the answer does not use it.'}


class FakeAI:
    """Fake question writer and reviewer, built from the real case's question. Mirrors the test fixtures' shapes."""
    def __init__(self, q0):
        self.value = phrase(q0)
        self.calls = {'dynamic_question_generation': 0, 'dynamic_candidate_review': 0, 'dynamic_observation_review': 0}

    def planner(self, raw):
        self.calls['dynamic_question_generation'] += 1
        payload = json.loads(json.loads(raw)['messages'][1]['content'])
        families = sorted(active(payload['state']))
        step = len(payload['observations'])
        questions = [f'Which document states {self.value}? (dry run {step + 1}a)',
                     f'What does the corpus say about {self.value}? (dry run {step + 1}b)']
        batch = [dict(question=q, target_ids=[TARGET], hypothesis_ids=families,
                      probe_type='direct_retrieval' if i == 0 else 'controlled_reformulation',
                      information_need='Dry run: check whether evidence for the question is retrievable.',
                      evidence_refs=['q0', 'R0/1'],
                      origins=[dict(value=self.value, source_refs=['q0'], use='questioned')],
                      predictions=[dict(hypothesis_id=f, observation=PREDICTIONS.get(f, f'Dry run prediction for {f}.'),
                                        assumptions='The probe can reach the corpus.',
                                        distinction='Compare evidence availability and its use; effects may overlap.')
                                   for f in families])
                 for i, q in enumerate(questions)]
        return a.serialize({'candidates': batch})

    def complete(self, stage, raw):
        self.calls[stage] += 1
        payload = json.loads(json.loads(raw)['messages'][1]['content'])
        if stage == 'dynamic_candidate_review':
            reviews = []
            for i, record in enumerate(payload['candidates']):
                families = record['draft']['hypothesis_ids']
                reviews.append(dict(value_uses=[dict(value=self.value, use='questioned')], candidate_id=record['candidate_id'],
                    pairs=[families[:2]], origin_coverage=True, presuppositions_grounded=True, meaning_preserved=True,
                    referents_grounded=True, answerable=True, nonredundant=True, self_contained=True,
                    context_compatible=True, independently_verifiable=i == 0, unsettled=True))
            return a.serialize({'reviews': reviews})
        event = payload['current_observation']
        stop = len(payload['observations']) + 1 >= 2
        return a.serialize(dict(
            assessment=dict(addresses_question='unknown', unsupported_assumptions='unknown', answer_facts_verified=False),
            findings=[dict(kind='response_assertion', source_ref=event['observation_id'] + '/response', quote=event['response'],
                           interpretation='A generated assertion, not independently verified fact')],
            changes=[], potentially_addressed=[TARGET] if stop else [], next_action='stop' if stop else 'continue',
            stop_reason='diagnostic_evidence_sufficient' if stop else None,
            stop_evidence_refs=[event['observation_id'] + '/response'] if stop else []))


class FakeRAG:
    architecture = 'Dragonball'

    def execute(self, request):
        passage = dict(id='dryrun_0', chunk_id='dryrun_0', doc_id='dryrun', text='Dry run passage: no real retrieval.')
        return ProbeEvidence('Dry run answer: no real generation.', [passage], [passage], query=request['question'],
                             retrieval_complete=True, context_verified=True, usage={})


class FakeClassifier:
    """Valid 'unknown' replies for every staged request; mirrors integration/tests/unified_fixtures.UnknownRunner."""
    model = DRY_MODEL
    temperature_policy = 'send'
    connection_metadata = {'api_base_url': DRY_URL}

    def __init__(self, case):
        self.case, self.requests = case, []

    def ask_json(self, **request):
        self.requests.append(request['stage'])
        stage = request['stage']
        unknown = dict(status='unknown', reason='Dry run: evidence not assessed.', evidence=[])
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
        else:
            raise AssertionError('Dry-run classifier has no fake reply for stage ' + stage)
        return {'parsed': value}


# ---------------------------------------------------------------- real services (execute mode) -----------------
class ModuleAClient:
    """Send the prepared Module A request bytes unchanged (OpenAI-compatible), with the shared spending guard."""
    def __init__(self, guard):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ[KEY_ENV], base_url=BASE_URL, max_retries=0, timeout=180)
        self.guard, self.records = guard, []

    def __call__(self, request_bytes):
        body = json.loads(request_bytes)
        if body.get('model') != MODEL:
            raise ValueError('Module A request model differs from the approved model')
        self.guard.before_request()
        response = self.client.chat.completions.create(**body)
        usage = response.usage.model_dump() if hasattr(response.usage, 'model_dump') else {}
        self.guard.observe(getattr(response, 'id', None), usage)
        self.records.append(dict(stage='module_a', usage=usage, served_model=getattr(response, 'model', None),
                                 finish_reason=response.choices[0].finish_reason))
        return response.choices[0].message.content.encode()


def real_services(guard, run_dir):
    from integration.dynamic_completion import CompletionClient
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
    completion = CompletionClient(MODEL, BASE_URL, KEY_ENV, 2, max_requests=40)
    completion.guard = guard   # one shared budget for every call

    def classifier(name):
        return MultiturnRunner(MODEL, [], [], api_base_url=BASE_URL, api_key_env=KEY_ENV, temperature_policy='send',
                               cache_namespace='U1_conditional_advisory_v1',
                               cache_path=str(run_dir / f'private/{name}_cache.json'),
                               checkpoint_path=str(run_dir / f'private/{name}_requests.jsonl'), spending_guard=guard)
    return completion, classifier


def real_rag_backend(config):
    import dragonball_probe as probe
    return RetrievalGenerationBackend('Dragonball', probe.retriever(), probe.selector(), probe.generator(),
                                      probe.renderer(), probe.capturer(), configuration_sha256=a.digest(asdict(config)))


def probe_config():
    import dragonball_probe as probe
    return ProbeConfig('Dragonball', probe.index_release(), probe.pipeline_sha256(), retrieval_k=8, selected_k=5,
                       generation=dict(model='meta-llama/Meta-Llama-3-8B-Instruct', temperature=0, max_output_tokens=256))


# ---------------------------------------------------------------- one case -------------------------------------
def run_case(query_id, opaque, case, b1_packet, args, guard, case_dir):
    folder = OUT / 'inputs/module_a' / opaque
    input_json = (folder / 'input.json').read_bytes()
    binding = a.SnapshotBinding(**json.loads((folder / 'binding.json').read_text()))
    execute = args.mode == 'execute'
    status = dict(query_id=query_id, mode=args.mode, rag=args.rag)

    # 1. Module A
    trace = json.loads(input_json)['trace']
    client = ModuleAClient(guard) if execute else None
    request_bytes = (folder / 'request.json').read_bytes()
    reply = client(request_bytes) if execute else a.serialize(fake_module_a(trace))
    # Always keep the model's own reply. Code then fills the IDs and byte offsets (prompt trace-first-v2,
    # module_a/normalize.py); every validator check still applies to the completed reply.
    (case_dir / 'private').mkdir(parents=True, exist_ok=True)
    (case_dir / 'private/module_a_reply.json').write_bytes(reply)
    completed = complete_reply(reply, input_json)
    (case_dir / 'private/module_a_reply_completed.json').write_bytes(completed)
    analysis = a.analyze(input_json, snapshot=binding, supplied_output_json=completed, max_input_bytes=131072)
    if execute and analysis['status'] == 'invalid_output':
        # One corrective retry naming the failed check (module_a/retry.py); its reply goes through the same checks.
        status['module_a_first_attempt'] = analysis.get('reason')
        retry = retry_request(request_bytes, completed, analysis['reason'], input_json)
        (case_dir / 'private/module_a_retry_request.json').write_bytes(retry)
        reply = client(retry)
        (case_dir / 'private/module_a_retry_reply.json').write_bytes(reply)
        completed = complete_reply(reply, input_json)
        (case_dir / 'private/module_a_retry_reply_completed.json').write_bytes(completed)
        analysis = a.analyze(input_json, snapshot=binding, supplied_output_json=completed, max_input_bytes=131072)
    write(case_dir / 'module_a_result.json', analysis)
    status['module_a'] = analysis['status']
    status['module_a_reason'] = analysis.get('reason')
    if client:
        status['module_a_call'] = client.records
    if analysis['status'] != 'validated_mock':
        status['b2'] = 'not_run_module_a_invalid'
        return status, None
    result_json = a.serialize(analysis)
    receipt = a.digest([asdict(binding), sha256(result_json).hexdigest()])
    original = Original(input_json, result_json, binding, receipt)

    # 2-3. B2 with U1 classification at the end; then B0 and B1 with the same classifier configuration
    model, url = (MODEL, BASE_URL) if execute else (DRY_MODEL, DRY_URL)
    # The classifier sees the case exactly as in the ours_v2 run: same field order, without this run's two
    # bookkeeping fields (they stay in the case for the B2 reconstructed-context check).
    native = deepcopy(base_projection(case))
    for key in ('dataset', 'generation_context_basis'):
        native['pipeline_metadata'].pop(key, None)
    router = UnifiedClassifierRouter(ClassifierExperiment.from_dict(experiment(model, url)), key_order_reference=native)
    settings = Settings(model=model, temperature=0, max_output_tokens=2048)
    owner = Owner('Dragonball', binding.case_id, binding.snapshot_id, binding.snapshot_sha256, 'B2-adaptive', 'adaptive',
                  a.digest([query_id, args.run_label])[:32], 1)
    controller = SyntheticB2(original, owner, budget=3, settings=settings)
    if execute:
        completion, make_classifier = real_services(guard, case_dir)
        planner = lambda raw: completion('dynamic_question_generation', raw)
        planner.completion_client = completion
        review_complete = completion
        classifier = make_classifier
    else:
        fake = FakeAI(case['original_question'])
        planner, review_complete = fake.planner, fake.complete
        classifier = lambda name: FakeClassifier(case)
    config = probe_config()
    backend = real_rag_backend(config) if args.rag == 'real' else FakeRAG()
    review = ReviewCapture(DiagnosticReviewer(review_complete, Settings(model=model, temperature=0, max_output_tokens=4000)))
    mapper = DatasetFinalMapper(router, 'single_turn', classifier('B2'), review.records)
    started = time.monotonic()
    b2 = execute_dynamic(controller, planner, ProbeExecutor(config, backend), review, mapper, case, output=case_dir / 'B2')
    status.update(b2=b2['status'], b2_failure=b2.get('failure'), b2_calls=b2.get('calls'), b2_stopping=b2.get('stopping'),
                  b2_seconds=round(time.monotonic() - started, 1))
    if not execute:
        status['fake_ai_calls'] = fake.calls

    base = FrozenBase.from_case(base_projection(case))
    predictions = {'B2': (b2.get('final_mapping') or {}).get('prediction')}
    conditions = (('B0', {}),) if b1_packet is None else (('B0', {}), ('B1', b1_packet))
    for condition, supplied in conditions:
        result = router.classify('single_turn', condition, base.condition(condition, supplied), classifier(condition))
        write(case_dir / f'{condition}/classification.json', result)
        predictions[condition] = result['prediction']
    status['base_evidence_sha256'] = base.sha256
    status['supported_failures'] = {k: (v or {}).get('supported_failures') for k, v in predictions.items()}
    return status, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--rag', choices=('fake', 'real'), default='fake')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-usd', type=float, default=SETTINGS['budget_usd'])
    parser.add_argument('--run-label', default='run1')
    parser.add_argument('--skip-b1', action='store_true', help='Run only B0 and our method (B2); no Xie B1 baseline.')
    parser.add_argument('--cases', default=','.join(CASES), help='Comma-separated subset, e.g. 2159 for a first 1-case run.')
    args = parser.parse_args()
    selected = tuple(c.strip() for c in args.cases.split(',') if c.strip())
    if not selected or set(selected) - set(CASES):
        parser.error('--cases must be a non-empty subset of ' + ','.join(CASES))
    if args.output.exists():
        parser.error('output exists; choose a new folder')
    changed = engine_lock.files_changed_since_lock(CLASSIFIER_VERSION)
    if changed:
        parser.error(f'classifier code differs from the locked {engine_lock.canonical(CLASSIFIER_VERSION)}: ' + ', '.join(changed[:5]))
    cases = {c['case_id']: c for c in json.loads((OUT / 'inputs/original_inputs.json').read_text())}
    opaque = {row['query_id']: row['opaque_case_id'] for row in json.loads((OUT / 'custodian/case_map.json').read_text())['cases']}
    guard = None
    if args.mode == 'execute':
        args.rag = 'real'
        approval = json.loads((OUT / 'approval.json').read_text()) if (OUT / 'approval.json').exists() else {}
        if approval.get('status') != 'approved' or not set(selected) <= set(approval.get('cases', [])) \
                or approval.get('model') != MODEL or not 0 < args.budget_usd <= float(approval.get('budget_usd', 0)):
            parser.error('approval.json must be status "approved", list these cases, the model, and a budget of at least --budget-usd')
        if not os.environ.get(KEY_ENV):
            parser.error(KEY_ENV + ' is not set; no paid request made')
        if not args.skip_b1 and not (OUT / 'inputs/b1_recomputed').exists():
            parser.error('Run recompute_b1_coverage.py --execute first: the saved B1 coverage judged a different answer')
        from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
        allowance = check_openrouter_allowance(BASE_URL, os.environ[KEY_ENV], args.budget_usd)
        guard = SpendingGuard(args.budget_usd)
    b1_folder = OUT / ('inputs/b1_recomputed' if args.mode == 'execute' else 'inputs/b1')

    args.output.mkdir(parents=True)
    summary = dict(mode=args.mode, rag=args.rag, classifier=dict(version=CLASSIFIER_VERSION, options=OURS), model=MODEL if args.mode == 'execute' else DRY_MODEL,
                   b1_source=str(b1_folder.relative_to(OUT)) + ('' if args.mode == 'execute' else
                       ' (STALE: judged a different answer; plumbing test only)'), cases={})
    if guard:
        summary['allowance_check'] = allowance
    summary['skip_b1'] = args.skip_b1
    all_predictions = {'B0': {}, 'B2': {}} if args.skip_b1 else {'B0': {}, 'B1': {}, 'B2': {}}
    with ExitStack() as stack:
        if args.mode == 'dry-run':   # no outbound network at all in a dry run
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('Dry run: network denied')))
            stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('Dry run: network denied')))
        for query_id in selected:
            case_dir = args.output / query_id
            b1_packet = None if args.skip_b1 else json.loads((b1_folder / f'{query_id}.json').read_text())
            try:
                status, predictions = run_case(query_id, opaque[query_id], deepcopy(cases[query_id]), b1_packet, args, guard, case_dir)
            except Exception as error:   # stop the whole run on the first unexpected error; never retry
                status, predictions = dict(query_id=query_id, status='error', error=type(error).__name__,
                                           message=str(error)[:300]), None
                summary['cases'][query_id] = status
                break
            summary['cases'][query_id] = status
            for condition, prediction in (predictions or {}).items():
                all_predictions[condition][query_id] = prediction
    for condition, values in all_predictions.items():
        write(args.output / f'predictions_by_query_{condition}.json', values)
    if guard:
        summary['spending'] = dict(budget_usd=float(guard.budget), reported_usd=float(guard.spent),
                                   responses_without_cost=guard.unknown_cost_responses)
    summary['api_calls_made'] = 'see spending' if guard else 0
    write(args.output / 'summary.json', summary)
    print(json.dumps({q: {k: v for k, v in s.items() if k in ('module_a', 'b2', 'b2_failure', 'status', 'error', 'message',
                                                              'supported_failures', 'b2_seconds')}
                      for q, s in summary['cases'].items()}, indent=2, default=str))


if __name__ == '__main__':
    main()
