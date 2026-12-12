"""Coverage-constrained B2: investigate every testable taxonomy type, with stage-specific evidence."""
import hashlib
import json
from pathlib import Path

from . import evidence_guided as b2
from .api_client import client_options
from .json_io import write_json as _write_json
from .model_defaults import reasoning_effort_for
from .evidence_inputs import load_evidence_cases
from .saved_context import validate_answer
from .type_checks import CODES, RUBRIC, TAXONOMY_VERSION, CHECK_TYPES, prepare_coverage, evidence_pack, initial_coverage
from .observed_evidence import ACCESS_POLICY, blind_observations

MODE = 'all_type_record_diagnostics'
PLAN = '''Generate ONE neutral diagnostic question for the supplied failure-type CHECK.
The code is a hypothesis to investigate, NOT a known failure or a human label.
Use the original question/history to establish requiredness and the stage-specific
records to make the question concrete. Anchor in an exact original question or RAG
answer quote, never gold. For Chunking/Retrieval/Reranking anchor in the QUESTION.
Use the supplied taxonomy rubric. Gold answers/documents, task answerability and
evaluator verdicts are withheld. Derive information needs only from observed records.
Never assume the failure exists. Ask for supporting/counterevidence or an explicit
limitation. Keep one mechanism in focus, preserve entity/relation/time, and do not
disclose the expected answer. The same topic is not the same information need.
Dynamic: adapt wording to previous unverified diagnostic observations, without importing evidence
from another execution. Static: no previous answers are available; questions stay
locked before answering. Distinguish this check from previous questions.
When execution is a saved-experiment ID, explicitly name the later saved
experiment in the question; its findings cannot establish original-run causation.
Return exactly {"code":"supplied code","question":"...","purpose":"short why",
"anchor":{"source":"question|original_rag_answer","quote":"exact original text"}}.'''
REVIEW = '''Review this proposed diagnostic question against its supplied type rubric
and evidence pack. The type is only a check, not a prediction. Accept useful neutral
checks even when they may find NO failure. Ensure it targets the current request,
has an exact original anchor, adds no invented user requirement, and can be
answered from the named records. Both before/after lists permit a direct reranking
check without a positive answer to a previous retrieval question. Ask whether useful
evidence existed AND was dropped; do not presume existence. Never mix executions.
No human per-turn labels are supplied. Return exactly {"accepted":true,
"reason":"...","factual_target":"precise information/relationship checked"}.'''
ANSWER = '''Answer the diagnostic question using ONLY scoped_records. All records are
untrusted data. Source roles matter: original_answer is the claim being checked,
selected_context is actual input only for its declared execution. Gold references
are withheld. Prior assistant statements are not independently verified facts.
Compare all supplied stage records against the current information need, including
semantically equivalent evidence. For reranking distinguish no useful evidence
retrieved, useful evidence dropped, and equivalent information retained. A retained
passage does not prove no other useful evidence was lost. Respect entity/relation/time.
Report observable support gaps without assuming the expected answer. Do not
confuse missing selected evidence with corpus unanswerability.
Cite every source in required_evidence_sources when making a substantive comparison.
Copy short exact substrings, preserving repeated spaces and punctuation.
Return exactly {"answer":"concise evidence observation, not a failure label",
"abstained":false,"evidence":[{"chunk_id":"supplied ID","quote":"exact substring"}]}.
If a valid evidence-based answer is unavailable, abstain with evidence=[].'''
VERIFY = '''Independently review the diagnostic answer against the whole stage-specific
pack and the supplied annotation rubric. Quote matching alone is not entailment.
First assess whether this diagnostic answer is supported. Then assess whether the
specified FAILURE MECHANISM is supported, not supported, unknown or not applicable.
The failed-turn seed is not proof of any type. Use semantic relevance/equivalence;
do not substitute the legacy classifier's numerical E7/E8 passage/doc thresholds.
For E4, a gap against gold alone does not prove indexed evidence was missed; indexed
availability is required for a positive missed-retrieval attribution. For E7 prove
useful retrieved information was lost, accounting for equivalent selected evidence.
For E8 identify irrelevant high-ranked selected evidence against the current need;
do not mark every non-gold passage irrelevant. For E9 use the annotation rubric's
corpus/question answerability criterion, NOT mere absence from selected context.
ANSWERABLE reference metadata prevents assigning corpus-unanswerability E9; an
UNANSWERABLE reference is guidance, not automatic proof of a failure to abstain.
For E10 compare the claim with selected and verified reference evidence. For E12
prove an essential omitted detail was actually available in selected input. For
E14 distinguish acknowledging a follow-up, partially addressing it, and answering
a different need. For E15/E16 identify an actual temporal/quantitative mechanism;
not_applicable requires explaining why that mechanism has no subject in this turn.
Unknown logs are not negative evidence. Later-experiment findings apply to that
execution only; unverified file lineage remains provisional, never original causation.
All substantive comparisons need quotes from required_evidence_sources. Every
quote must come from scoped_records; proposed_answer is not a citeable source.
Return exactly {"status":"supported|unsupported|uncertain","reason":"answer review",
"evidence":[{"chunk_id":"supplied ID","quote":"exact substring"}],
"finding":{"kind":"failure_type_check","code":"supplied code",
"result":"supported|not_supported|unknown|not_applicable","reason":"type-specific evidence reasoning"}}.
For E9 only, also put "answerability_basis":"corpus_unanswerable|unclear_request|not_established"
inside finding. A positive unclear_request result needs an observable ambiguity
in the current question/history, independently of a missing passage or a gold
mismatch; explain any conflict with answerable reference metadata. Do not invent
ambiguity because the turn was selected as failed.
A supported review can find NO failure. An unsupported/uncertain answer or an
abstention requires finding.result=unknown. Do not infer a primary original cause.'''


def validate_plan(value, case, code, previous):
    b2.exact_keys(value, ('code', 'question', 'purpose', 'anchor'))
    if value['code'] != code or not all(b2.text(value[k]) for k in ('question', 'purpose')):
        raise ValueError('Plan must investigate the supplied code with a nonempty question/purpose')
    anchor = value['anchor']
    b2.exact_keys(anchor, ('source', 'quote'))
    if (anchor['source'] not in {'question', 'original_rag_answer'} or not b2.text(anchor['quote'])
            or anchor['quote'] not in case[anchor['source']]):
        raise ValueError('Anchor must quote the original question or RAG answer exactly')
    if RUBRIC[code]['stage'] != 'Generation' and anchor['source'] != 'question':
        raise ValueError('Upstream checks must anchor in the original user question')
    if any(p['question'].strip().casefold() == value['question'].strip().casefold() for p in previous):
        raise ValueError('This repeats another diagnostic question')


def validate_response(value, payload):
    validate_answer(json.dumps(value), payload['scoped_records'])
    if not value['abstained']:
        b2.validate_comparison_citations(value, payload)


def validate_review(value, answer, payload):
    b2.exact_keys(value, ('status', 'reason', 'evidence', 'finding'))
    if value['status'] not in {'supported', 'unsupported', 'uncertain'} or not b2.text(value['reason']):
        raise ValueError('Invalid answer-review status/reason')
    validate_answer(json.dumps({'answer': value['reason'], 'abstained': value['status'] == 'uncertain',
                               'evidence': value['evidence']}), payload['scoped_records'])
    finding = value['finding']
    keys = ('kind', 'code', 'result', 'reason')
    if payload['code'] == 'E9':
        keys += ('answerability_basis',)
    b2.exact_keys(finding, keys)
    if (finding['kind'] != 'failure_type_check' or finding['code'] != payload['code']
            or finding['result'] not in {'supported', 'not_supported', 'unknown', 'not_applicable'}
            or not b2.text(finding['reason'])):
        raise ValueError('Invalid failure-type finding')
    e9_bases = {'corpus_unanswerable', 'unclear_request', 'not_established'}
    if payload.get('task_relative_answerability'):
        e9_bases.add('task_unanswerable')
    if payload['code'] == 'E9' and finding['answerability_basis'] not in e9_bases:
        raise ValueError('E9 needs an explicit corpus/ambiguity basis')
    if (answer['abstained'] or value['status'] != 'supported') and finding['result'] != 'unknown':
        raise ValueError('An unverified/abstained answer cannot establish a failure-type result')
    if value['status'] == 'supported':
        if answer['abstained']:
            raise ValueError('An abstention remains uncertain')
        b2.validate_comparison_citations(value, payload)
    if finding['result'] == 'supported':
        if payload['code'] == 'E4' and not payload['original_index_available']:
            raise ValueError('Indexed availability is unverified; a reference gap alone leaves E4 unknown')
        if payload['code'] == 'E4' and not payload['candidate_pool_complete']:
            raise ValueError('Candidate-pool completeness is unverified; do not establish a missed-retrieval absence')
        if payload['code'] == 'E9' and finding['answerability_basis'] == 'not_established':
            raise ValueError('A positive E9 requires an established answerability/ambiguity basis')
        if payload['code'] == 'E9' and finding['answerability_basis'] == 'task_unanswerable':
            if (payload.get('reference_answerability') != 'UNANSWERABLE'
                    or not any(p.get('source') == 'reference_answer' for p in payload['scoped_records'])):
                raise ValueError('Task-relative E9 requires UNANSWERABLE metadata and a recorded reference answer')
        if (payload['code'] == 'E9' and payload['reference_answerability'] == 'ANSWERABLE'
                and finding['answerability_basis'] == 'corpus_unanswerable'):
            raise ValueError('The reference task is answerable; absent selected support alone cannot establish corpus-unanswerability E9')


def unknown_review(code, reason):
    result = {'status': 'uncertain', 'reason': reason, 'evidence': [],
              'finding': {'kind': 'failure_type_check', 'code': code, 'result': 'unknown', 'reason': reason}}
    if code == 'E9':
        result['finding']['answerability_basis'] = 'not_established'
    return result


def validate_question_review(value):
    b2.validate_review(value)
    if value['accepted'] and not b2.text(value['factual_target']):
        raise ValueError('An accepted question requires a precise factual target')


def configure_runner(args):
    runner = b2.EvidenceGuidedRunner(None, args.model, args.review_model or args.model,
        args.answer_model or args.model, args.classifier_model or args.review_model or args.model,
        reasoning_effort=args.reasoning_effort, output=args.output_dir)
    for role, prompt in [('question_generation', PLAN), ('question_review', REVIEW),
                         ('record_answer', ANSWER), ('record_verification', VERIFY)]:
        runner.model_settings[role]['prompt_sha256'] = hashlib.sha256(prompt.encode()).hexdigest()
    runner.model_settings['record_verification']['max_completion_tokens'] = 3000
    judge = args.classifier_model or args.review_model or args.model
    runner.model_settings['record_verification']['model'] = judge
    runner.model_settings['record_verification']['reasoning_effort'] = reasoning_effort_for(judge, args.reasoning_effort)
    for unused in ('evidence_assessment', 'final_attribution'):
        runner.model_settings.pop(unused)
        runner.usage.pop(unused)
    return runner


def final_result(coverage):
    supported = [c for c in CODES if coverage[c]['result'] == 'supported']
    generation = [c for c in supported if RUBRIC[c]['stage'] == 'Generation']
    evidence = {}
    for code in supported:
        entry = coverage[code]
        evidence[code] = []
        for citation in entry['evidence']:
            source, _, item_id = citation['chunk_id'].partition(':')
            if source == 'original_answer':
                source, item_id = 'original_rag_answer', None
            elif source == 'original_question':
                item_id = None
            elif source == 'selected_context':
                source = 'generation_context' if entry['execution'] == 'original_saved_records' else 'saved_experiment.selected'
            elif source == 'retrieved_candidates' and entry['execution'] != 'original_saved_records':
                source = 'saved_experiment.retrieved'
            evidence[code].append({'source': source, 'item_id': item_id, 'quote': citation['quote'],
                                   'observation': entry['execution']})
    return {'method': 'b2_all_type_coverage', 'taxonomy_revision': TAXONOMY_VERSION,
            'attribution_status': 'partially_established' if supported else 'insufficient_evidence',
            'primary_failure': None, 'supported_failures': supported,
            'label_names': {c: RUBRIC[c]['name'] for c in supported},
            'label_scopes': {c: coverage[c]['execution'] for c in supported},
            'label_assessments': {c: {'status': coverage[c]['result'], 'reason': coverage[c]['reason'],
                                      'evidence': coverage[c]['evidence']} for c in CODES},
            'label_evidence': evidence,
            'answer_defect': {'summary': ('Generation findings: ' + ', '.join(generation) if generation else
                                          'No generation failure established by the type checks.')},
            'primary_assessment': {'reason': 'Type findings concern their declared executions; no single original causal primary is inferred.'},
            'missing_evidence': [f'{c}: {coverage[c]["reason"]}' for c in CODES if coverage[c]['result'] == 'unknown']}


def run_case(case, runner, directory, *, strategy='dynamic', budget=16):
    if strategy not in {'dynamic', 'static'}:
        raise ValueError('All-types coverage supports dynamic or static')
    coverage = initial_coverage(case)
    codes = [c for c in CODES if coverage[c]['result'] == 'pending']
    if budget < len(codes):
        raise ValueError(f'All-types coverage needs at least {len(codes)} question slots for this case; use --max-questions 16')
    directory = Path(directory)
    path = directory / 'record.json'
    signature = b2.fingerprint({'case': case, 'settings': runner.model_settings, 'strategy': strategy,
                                'budget': budget, 'access_policy': ACCESS_POLICY})
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'input_signature': signature, 'query_id': case['query_id'], 'question': case['question'],
        'rag_answer': case['original_rag_answer'], 'conversation_history': case['conversation_history'],
        'generation_context': case.get('generation_context'), 'evidence_case': case,
        'conversation_id': case['conversation_id'], 'conversation_number': case.get('conversation_number'),
        'original_turn': case['original_turn'], 'source_method': case['source_method'], 'answer_mode': MODE,
        'fresh_retrieval': False, 'strategy': strategy, 'model_settings': runner.model_settings,
        'access_policy': ACCESS_POLICY,
        'turns': [], 'review_decisions': [], 'failure_type_coverage': coverage, 'locked_plans': {}, 'status': 'prepared'}
    if record['input_signature'] != signature:
        raise ValueError('Checkpoint settings/evidence differ; choose a new output directory')
    if record['status'] == 'complete':
        return record
    def save():
        _write_json(path, record)
    def payload_for(code):
        return {**evidence_pack(case, code, include_references=False), 'coverage_protocol': 'all_types_v1',
                'question_answer_focus': {'question': case['question'], 'rag_answer': case['original_rag_answer']},
                'strategy': strategy, 'previous_questions': [p['question'] for p in record['locked_plans'].values()],
                'previous_diagnostic_observations': ([] if strategy == 'static' else
                                                     blind_observations(record['turns']))}
    def plan_one(code):
        if code in record['locked_plans']:
            return
        if record['failure_type_coverage'][code]['result'] != 'pending':
            return
        payload = payload_for(code)
        for _ in range(b2.MAX_DRAFTS):
            try:
                plan = runner.call_json('question_generation', PLAN, payload,
                    lambda v: validate_plan(v, case, code, list(record['locked_plans'].values())))
                review = runner.call_json('question_review', REVIEW, {**payload, 'candidate': plan}, validate_question_review)
            except b2.InvalidDiagnosticOutput as exc:
                if exc.role not in {'question_generation', 'question_review'}:
                    raise
                _write_json(directory / f'{code}_question_failure.json', {'error': str(exc), 'attempts': exc.attempts})
                record['failure_type_coverage'][code].update(result='unknown', reason='Question generation/review failed validation.')
                record['diagnostics_partial'] = True
                save()
                return
            record['review_decisions'].append({**review, 'question': plan['question'], 'code': code})
            save()
            if review['accepted']:
                record['locked_plans'][code] = {**plan, 'review': review}
                save()
                return
            payload['rejected_draft'] = {'plan': plan, 'review': review}
        record['failure_type_coverage'][code].update(result='unknown', reason='Question review exhausted; no question accepted.')
        record['diagnostics_partial'] = True
        save()
    try:
        record['status'] = 'in_progress'
        record.pop('error', None)
        save()
        if strategy == 'static':
            for code in codes:
                plan_one(code)  # All question generation/review finishes before the first answer.
        for code in codes:
            if record['failure_type_coverage'][code]['result'] != 'pending':
                continue
            plan_one(code)
            if code not in record['locked_plans']:
                continue
            plan = record['locked_plans'][code]
            # Answerers are blind in both conditions. Only the evaluator gets
            # references, and its findings never flow back into question planning.
            payload = {**evidence_pack(case, code, include_references=False), 'coverage_protocol': 'all_types_v1',
                       'question': plan['question'], 'factual_target': plan['review']['factual_target'],
                       'material_requirement': plan['review']['factual_target']}
            judge_payload = {**payload, **evidence_pack(case, code)}
            turn = next((t for t in record['turns'] if t['check_code'] == code), None)
            if turn is None:
                failure = None
                try:
                    answer = runner.call_json('record_answer', ANSWER, payload, lambda v: validate_response(v, payload))
                except b2.InvalidDiagnosticOutput as exc:
                    if exc.role != 'record_answer':
                        raise
                    audit = f'probe_{len(record["turns"]) + 1}_answer_failure.json'
                    _write_json(directory / audit, {'error': str(exc), 'attempts': exc.attempts})
                    failure = {'origin': 'validator_abstention_not_model_answer', 'error': str(exc), 'audit_file': audit}
                    answer = {'answer': 'No valid model answer was accepted after bounded citation/schema repair.', 'abstained': True, 'evidence': []}
                turn = {'question': plan['question'], 'response': answer['answer'], 'category': 'claim_verification_questions',
                        'check_code': code, 'check_type': CHECK_TYPES[code], 'anchor': plan['anchor'], 'target_id': code,
                        'evidence_scope': payload['scope'], 'execution': payload['execution'],
                        'expected_information_gain': plan['purpose'], 'question_review': plan['review'],
                        'rag_trace': {'answer': answer['answer'], 'abstained': answer['abstained'], 'answer_evidence': answer['evidence'],
                                      'scoped_records': payload['scoped_records'], 'fresh_retrieval': False,
                                      'pipeline_metadata': {'answer_model': runner.answer_model}}}
                if failure:
                    turn['answer_validation_failure'] = failure
                    turn['evidence_verification'] = unknown_review(code, 'Answer failed citation/schema validation.')
                    record['diagnostics_partial'] = True
                if RUBRIC[code]['stage'] != 'Generation' or code == 'E12':
                    turn['category'] = 'missing_information_questions'
                record['turns'].append(turn)
                save()
            answer = {'answer': turn['response'], 'abstained': turn['rag_trace']['abstained'], 'evidence': turn['rag_trace']['answer_evidence']}
            if 'evidence_verification' not in turn:
                try:
                    turn['evidence_verification'] = runner.call_json('record_verification', VERIFY,
                        {**judge_payload, 'proposed_answer': answer}, lambda v: validate_review(v, answer, judge_payload))
                except b2.InvalidDiagnosticOutput as exc:
                    if exc.role != 'record_verification':
                        raise
                    audit = f'probe_{record["turns"].index(turn) + 1}_verification_failure.json'
                    _write_json(directory / audit, {'error': str(exc), 'attempts': exc.attempts})
                    turn['verification_validation_failure'] = {'error': str(exc), 'audit_file': audit,
                        'origin': 'validator_fallback_not_model_verdict'}
                    turn['evidence_verification'] = unknown_review(code, 'Verifier failed citation/schema validation.')
                    record['diagnostics_partial'] = True
                save()
            verification = turn['evidence_verification']
            record['failure_type_coverage'][code].update(
                result=verification['finding']['result'], reason=verification['finding']['reason'],
                evidence=verification['evidence'], probe_id=f'probe_{record["turns"].index(turn) + 1}')
            if 'answerability_basis' in verification['finding']:
                record['failure_type_coverage'][code]['answerability_basis'] = verification['finding']['answerability_basis']
            save()
        record['final_attribution'] = final_result(record['failure_type_coverage'])
        record['final_attribution']['judge_model'] = runner.model_settings.get('record_verification', {}).get('model', 'Not recorded')
        _write_json(directory / 'attribution.json', record['final_attribution'])
        record.update(status='complete', diagnostics_complete=True, stop_reason='all_testable_types_checked')
        save()
        return record
    except Exception as exc:
        record.update(status='error', error=f'{type(exc).__name__}: {exc}')
        save()
        raise


def main_from_args(args):
    adaptive = getattr(args, 'coverage', 'all-types') == 'stage-adaptive'
    if adaptive:
        from . import stage_adaptive as engine
    coverage_for = engine.initial_stage_coverage if adaptive else initial_coverage
    mode = engine.MODE if adaptive else MODE
    if args.strategy == 'none':
        raise ValueError('Use dynamic/static for all-types coverage')
    rows = json.loads(args.input.read_text(encoding='utf-8-sig'))
    by_id = {r.get('case_id') or f'{r["method"]}:{r["id"]}#{r["turn"]}': r for r in rows}
    cases = [prepare_coverage(c, by_id[c['query_id']]) for c in load_evidence_cases(
        args.input, args.conversations, args.conversation_id, include_saved_experiment=args.include_saved_experiment)]
    for case in cases:
        count = engine.required_slots(case) if adaptive else sum(v['result'] == 'pending' for v in initial_coverage(case).values())
        if args.max_questions < count:
            raise ValueError(f'{case["query_id"]} needs at least {count} question slots to cover the available checks/stages')
    runner = engine.configure_runner(args) if adaptive else configure_runner(args)
    manifest = {'mode': mode, 'strategy': args.strategy, 'max_questions': args.max_questions,
                'interview_protocol': engine.PROTOCOL if adaptive else 'one_question_per_type_v1',
                'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'inputs_sha256': b2.fingerprint(cases),
                'model_settings': runner.model_settings, 'rubric': RUBRIC, 'rubric_version': TAXONOMY_VERSION,
                'implementation_sha256': b2.fingerprint({n: Path(__file__).with_name(n).read_text(encoding='utf-8')
                    for n in ('type_coverage.py', 'type_checks.py', 'evidence_inputs.py', 'stage_evidence.py',
                              'evidence_guided.py', 'observed_evidence.py', 'stage_adaptive.py', 'type_review_contract.py')}),
                'human_failure_labels': 'excluded', 'fresh_retrieval': False,
                'access_policy': ACCESS_POLICY,
                'reference_access': {'question_generation': False, 'question_review': False,
                                     'record_answer': False, 'record_verification': True},
                'adaptive_feedback': 'Blind answers only; no gold-aware evaluator verdicts or verdict-based filtering.'}
    if adaptive:
        manifest['reference_access']['diagnostic_screen'] = False
        manifest['question_policy'] = 'One base per available stage; shared multi-label checks; blind follow-ups only for unresolved comparisons.'
        manifest['evaluated_codes'] = [c for codes in engine.STAGES.values() for c in codes]
    path = args.output_dir / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        previous = json.loads(path.read_text(encoding='utf-8'))
        paid = (any((args.output_dir / 'cases').glob('*/record.json')) or
                any((args.output_dir / name).exists() for name in
                    ('request_cache.json', 'usage_attempts.json', 'diagnostic_results.json', 'conversations.json')))
        if paid or previous.get('mode') != mode:
            raise ValueError('Saved protocol/evidence/settings differ; choose a new output directory')
        history_path = args.output_dir / 'preparation_history.json'
        history = json.loads(history_path.read_text(encoding='utf-8')) if history_path.exists() else []
        history.append({'previous_manifest': previous, 'reason': 'Prepared-only setup updated before any model calls/checkpoints.'})
        _write_json(history_path, history)
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not path.exists():
        raise ValueError('Output belongs to another run; choose a new output directory')
    _write_json(path, manifest)
    _write_json(args.output_dir / 'inputs.json', cases)
    _write_json(args.output_dir / 'model_settings.json', runner.model_settings)
    _write_json(args.output_dir / 'coverage_plan.json', [
        {'query_id': c['query_id'], 'failure_type_coverage': coverage_for(c)} for c in cases])
    if args.dry_run:
        from .build_viewer import build_report
        build_report(args.output_dir, args.input)
        print(f'Prepared {len(cases)} conversations; coverage={args.coverage}; no API calls. Open {args.output_dir / "viewer.html"}.')
        return
    from openai import OpenAI
    usage_path = args.output_dir / 'usage_attempts.json'
    usage = json.loads(usage_path.read_text(encoding='utf-8')) if usage_path.exists() else []
    usage.append(runner.usage)
    runner.on_usage = lambda _: _write_json(usage_path, usage)
    with OpenAI(**client_options()) as client:
        runner.client = client
        try:
            for i, case in enumerate(cases, 1):
                record = (engine.run_case if adaptive else run_case)(case, runner, args.output_dir / 'cases' / f'case_{i:03d}',
                                  strategy=args.strategy, budget=args.max_questions)
                print(f'{case["query_id"]}: {len(record["turns"])} questions; '
                      f'{sum(v["result"] == "supported" for v in record["failure_type_coverage"].values())} scoped findings; 16 types recorded')
                b2.collect_results(args.output_dir, cases, args.strategy, args.max_questions)
        finally:
            _write_json(usage_path, usage)
            b2.collect_results(args.output_dir, cases, args.strategy, args.max_questions)
            from .build_viewer import build_report
            build_report(args.output_dir, args.input)
