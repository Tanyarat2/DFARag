"""Gold-blind stage interviews: shared evidence questions, E4-E16 coverage."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from . import evidence_guided as b2, type_coverage as typed
from .json_io import write_json as _write_json
from .observed_evidence import ACCESS_POLICY, blind_observations
from .saved_context import validate_answer
from .type_checks import RUBRIC, evidence_pack, initial_coverage
from .type_review_contract import required_sources, validate_item, recover_valid_items

MODE = 'stage_adaptive_record_diagnostics'
PROTOCOL = 'stage_adaptive_v3'
STAGES = {'Retrieval': ('E4', 'E5', 'E6'), 'Reranking': ('E7', 'E8'),
          'Generation': tuple(f'E{i}' for i in range(9, 17))}
PLAN = '''Generate ONE concrete evidence-inspection question, anchored in the original
question or RAG answer. The taxonomy codes are hypotheses, never known failures.
Gold answers/documents, gold-aware verdicts and human annotations are withheld.
Base question: cover the supplied stage checks through ONE shared evidence task.
Retrieval: identify the exact facts/relations the user needs; check which candidate
passages supply each, which only share the topic/keywords, and which address a
different meaning, entity or earlier turn. Ask for passage IDs and exact quotes.
Reranking: trace those SAME needed facts through the matching retrieved/selected
lists. Check useful evidence lost AND irrelevant evidence retained/high-ranked,
allowing equivalent selected support. Retrieval failure does not rule out reranking
failure for a different fact; keep every material requirement under inspection.
Generation: compare the current question/history, selected evidence and original
answer claim by claim for unsupported assertions, essential omissions, interpretation,
alignment, time and quantities. Distinguish absent selected support from corpus
unanswerability, and do not guess parametric origin. These codes are separate checks,
not increasingly severe levels of the same error. Report non-applicability honestly.
Follow-up: focus ONLY on unresolved checks and their specific missing evidence.
Use prior blind observations, never assume they are correct. Do not repeat a
resolved comparison, invent an expected answer, or ask for unavailable logs.
Avoid random chunk trivia, a new user task, and paraphrases that alter user intent.
These are frozen record inspections: rewriting the question does NOT run retrieval.
Later experiment records belong only to their named execution; explicitly name
the later saved experiment when inspecting it. Do not mix them with original input.
Static: all questions are locked before any diagnostic answers; choose distinct
complementary comparisons without assuming outcomes. Dynamic: use actual observations.
Return exactly {"codes":["E4"],"question":"...","purpose":"short why",
"anchor":{"source":"question|original_rag_answer","quote":"exact original text"}}.
The base question codes must include ALL requested stage codes. Follow-up codes
must be a nonempty subset of requested_codes. Preserve the original information need.'''
REVIEW = '''Review this neutral diagnostic question using only its blind evidence pack.
Require a concrete original anchor, one coherent evidence task, and no expected
answer or per-turn label. A base question must support the supplied stage checklist
through a shared comparison; simply naming codes is insufficient. A follow-up must
address the specified unresolved information and differ from previous comparisons.
Do not demand unavailable logs, optional facts, or gold answers. Check that retrieval
and reranking trace the SAME requested facts; do not stop checking other mechanisms
after finding one. Keep original and later executions separate. Return exactly
{"accepted":true,"reason":"...","factual_target":"precise information checked"}.'''
ANSWER = typed.ANSWER + '''
For this stage interview, make a concise evidence table in the answer text:
requested fact/claim | relevant passage IDs/quotes | stage observation | limitation.
Inspect ALL requested mechanisms, including possible co-occurring defects.
Use only the supplied records, never expected gold facts. An absence conclusion
requires inspecting the entire relevant list; a single quote is not proof of absence.'''
PLAN += '''
Quality requirements: keep each requested fact/relationship distinct throughout the
interview. For retrieval ask for a compact relevance profile of the WHOLE candidate
list: directly useful / topic-only / wrong meaning or actor / irrelevant, with counts
and passage IDs. A few useful hits do not establish good overall relevance. Keep
semantic drift separate from low relevance; do not infer intent from keyword matches.
For reranking require a fact-by-fact retained/lost/equivalent comparison and inspect
irrelevant retained passages independently. A dropped optional example is not an
essential loss. Preserve the user's actor and action scope: a policy proposal by a
government is not automatically a compensation option available to an employer.
For generation ask which EXACT original claims lack selected support, whether the
answer admits uncertainty for the exact current request, and which essential requested
facts were available but omitted. Distinguish facts from conditional statements.
Do not ask generic lists of E-codes or bundle eight unrelated questions into one.'''
ANSWER += '''
For retrieval include the whole-pool relevance profile (counts and IDs) and a
separate support/gap observation for each required fact. Do not decide E5 solely
from one useful passage. For reranking separate required evidence from merely
optional elaboration, and relevant-but-incomplete from actually irrelevant text.
For generation quote the precise contested original claims and explain whether
their wording asserts a fact, qualifies uncertainty, or changes the current need.'''
SCREEN = '''Assess what this diagnostic answer establishes for EACH supplied mechanism,
using only the observed records and blind diagnostic dialogue. You have NO gold,
answerability metadata or independent evaluator findings. This is an information
sufficiency screen, NOT final failure attribution. Exact citation matches alone
are not semantic verification. Evaluate the precise request and the whole supplied
lists, including equivalent evidence and different requested aspects.
For each code independently choose:
- resolved: enough scoped observation to submit this check to the final evaluator;
  explain the concrete comparison completed, with supporting exact source quotes.
  This does not mean the failure occurred and does not resolve any other code.
- needs_followup: an available-record comparison remains unclear; specify the
  exact distinct next check that could resolve it. Do not request missing logs.
- unavailable: no additional question on these records could resolve the gap.
All unavailable_checks must stay unavailable. Never infer missed retrieval without
indexed availability/completeness or parametric origin from an unsupported claim.
Do not mark E5/E6 resolved merely because E4 is suspected, or E8 resolved because
E7 is suspected. Generation checks are independent too. Inspect time/number errors
only where applicable; explaining no applicable subject can resolve such a check.
An abstained/invalid answer cannot resolve a code. Do not repeatedly ask a question
whose missing evidence is unavailable. For static, this screen never changes plans.
Return exactly {"checks":[{"code":"E4","status":"resolved|needs_followup|unavailable",
"reason":"specific comparison or limitation","next_check":"specific question need, or empty",
"evidence":[{"chunk_id":"supplied ID","quote":"exact substring"}]}]}.
Include every stage code once, in the supplied order.'''
SCREEN = SCREEN.replace('"reason":"specific comparison or limitation",',
    '"basis":"comparison|not_applicable|missing_records|unresolved","reason":"specific comparison or limitation",')
SCREEN = SCREEN.replace('"status":"resolved|needs_followup|unavailable"',
                        '"status":"resolved|needs_followup|unavailable|not_applicable"')
SCREEN += '''
Use basis=comparison for resolved checks, except not_applicable for E15/E16 with
no temporal/numerical subject. needs_followup uses unresolved; unavailable uses
missing_records. A resolved comparison needs the source roles in citation_contracts
for that code. For E5, an observation that SOME useful evidence exists is not a
whole-pool relevance assessment: ask further unless the answer examined both the
useful and weak/irrelevant candidates. For E7 show requiredness, the matching loss,
and absence of equivalent selected support. Do not call topic-related trivia a loss.
Do not resolve all generation checks from a generic supported-claim observation;
each independent mechanism needs its own scoped comparison or applicability reason.'''
SCREEN += '''
status=not_applicable is also allowed ONLY for E15/E16, with basis=not_applicable
and an original-answer quote showing the absence of a material temporal/numerical
subject. A formatting/citation failure is NOT missing source evidence. Keep such
checks unresolved; do not say no further answerable check merely because validation failed.'''
JUDGE = typed.VERIFY + '''
The single-code JSON above defines EACH review item, not the outer response.
Replace its outer return instruction with the batch schema below.
Evaluate EACH evaluation_code independently using the original stage records and
the supplied diagnostic_probes. Gold is allowed here only, after the interview ends.
No positive code excludes another code. Distinguish insufficient investigation from
evidence of no failure. A code not actually investigated by the questions/answers
must remain unknown. New analyst success is not proof of original-model causation.
For each code give the probe_ids whose actual observations support this review.
Return exactly {"assessments":[{"code":"E5","probe_ids":["probe_1"],"review":
{the single-code review object specified above}}]} in evaluation_codes order.
Use only supplied probe IDs. Scope every finding to this pack's execution.
The review evidence must quote original scoped_records, not diagnostic answer text.'''
JUDGE += '''
Use citation_contracts[code] as the minimum source roles for EACH review; do NOT
require all stage sources in every code. E15/E16 not_applicable need an answer quote
and a precise explanation, not artificial gold/question citations. Exact quotes
still do not establish semantic validity.
Execution scope is binding: when execution is saved-experiment:..., evaluate the
recorded before/after behavior provisionally. Missing ORIGINAL logs do not prevent
findings about this LATER record pair. Unverified file lineage must be disclosed;
it is not by itself a reason to discard a matched ID/rank/text comparison. Do not
claim original-run causation. Invalid or mismatched pairs are never supplied as valid.
E5: inspect the whole relevance profile, not just whether ANY useful hit exists.
Do not use an arbitrary numeric threshold or automatically label all mixed pools.
E7: show loss of evidence needed for the actual user request, not every optional
same-topic detail. E8: relevance to ANY essential subquestion counts as relevance;
missing another subquestion alone does not make a passage irrelevant.
E9 has an additional allowed answerability_basis: task_unanswerable. If task metadata
is UNANSWERABLE and the reference explicitly cannot answer the exact requested fact,
judge abstention relative to this benchmark task; a new exhaustive corpus search is
not required. This does not prove global corpus unanswerability. A positive E9 STILL
needs a quoted original assertion that gives an unjustified substantive answer to
that unanswerable aspect without acknowledging the limitation. Metadata alone cannot
establish E9; a qualified conditional or a properly acknowledged limitation may not
be a failure. Quote question, original answer and reference. ANSWERABLE metadata
cannot support task_unanswerable. For ambiguous requests use unclear_request only
when the observable wording/history establishes ambiguity. Do not conflate E9/E10.
For E10, being absent from selected passages is a support gap to investigate; do
not assume a claim is fabricated when verified references support it. Conversely,
do not require proof that a claim is false everywhere in the corpus. Assess the
specific claim against the actual selected input and verified references, and
explain uncertainty where fabrication and external knowledge cannot be distinguished.'''


def configure_runner(args):
    runner = typed.configure_runner(args)
    for role, prompt in [('question_generation', PLAN), ('question_review', REVIEW),
                         ('record_answer', ANSWER), ('record_verification', JUDGE)]:
        runner.model_settings[role]['prompt_sha256'] = hashlib.sha256(prompt.encode()).hexdigest()
    runner.model_settings['record_verification']['max_completion_tokens'] = 6000
    runner.model_settings['diagnostic_screen'] = {**runner.model_settings['question_review'],
        'max_completion_tokens': 4000, 'prompt_sha256': hashlib.sha256(SCREEN.encode()).hexdigest()}
    runner.usage['diagnostic_screen'] = deepcopy(runner.usage['question_review'])
    return runner


def stage_pack(case, stage, *, references=False):
    packs = [evidence_pack(case, c, include_references=references) for c in STAGES[stage]]
    records = {p['chunk_id']: p for pack in packs for p in pack['scoped_records']}
    return {**packs[0], 'stage': stage, 'codes': list(STAGES[stage]),
            'coverage_protocol': 'all_types_v1',
            'rubrics': {c: RUBRIC[c] for c in STAGES[stage]},
            'citation_contracts': {c: required_sources(c, {'scoped_records': list(records.values())})
                                   for c in STAGES[stage]},
            **({'task_relative_answerability': True} if references else {}),
            'scoped_records': list(records.values()),
            'required_evidence_sources': sorted({s for p in packs for s in p['required_evidence_sources']}),
            'missing_evidence': list(dict.fromkeys(m for p in packs for m in p['missing_evidence']))}


def unavailable_checks(case, stage):
    result = {}
    for code in STAGES[stage]:
        pack = evidence_pack(case, code, include_references=False)
        if pack['missing_evidence']:
            result[code] = ' '.join(pack['missing_evidence'])
        if code == 'E4' and not pack['original_index_available']:
            result[code] = 'Matching indexed availability is unverified; a question cannot establish missed indexed evidence.'
        elif code == 'E4' and not pack['candidate_pool_complete']:
            result[code] = 'Candidate-pool completeness is unverified; missed-retrieval absence remains unknown.'
    return result


def initial_stage_coverage(case):
    coverage = initial_coverage(case)
    for code in ('E1', 'E2', 'E3'):
        coverage[code].update(result='unknown', reason='Outside this E4-E16 interview protocol.')
    for stage in STAGES:
        for code, reason in unavailable_checks(case, stage).items():
            coverage[code].update(result='unknown', reason=reason)
    return coverage


def available_stages(case):
    ledger = initial_stage_coverage(case)
    return [s for s, codes in STAGES.items() if any(ledger[c]['result'] == 'pending' for c in codes)]


def required_slots(case):
    return len(available_stages(case))


def validate_plan(value, case, payload, previous):
    b2.exact_keys(value, ('codes', 'question', 'purpose', 'anchor'))
    codes = value['codes']
    if (not isinstance(codes, list) or not codes or any(c not in payload['requested_codes'] for c in codes)
            or len(set(codes)) != len(codes)):
        raise ValueError('Question codes must be distinct requested mechanisms')
    if payload['question_kind'] == 'base' and set(codes) != set(payload['requested_codes']):
        raise ValueError('A base evidence question must cover every stage check')
    typed.validate_plan({k: value[k] for k in ('question', 'purpose', 'anchor')} | {'code': codes[0]},
                        case, codes[0], previous)


def validate_screen(value, payload, answer):
    b2.exact_keys(value, ('checks',))
    if (not isinstance(value['checks'], list) or any(not isinstance(c, dict) for c in value['checks'])
            or [c.get('code') for c in value['checks']] != payload['codes']):
        raise ValueError('Screen must check each stage code independently in order')
    for check in value['checks']:
        b2.exact_keys(check, ('code', 'status', 'basis', 'reason', 'next_check', 'evidence'))
        status = check['status']
        if status not in {'resolved', 'needs_followup', 'unavailable', 'not_applicable'} or not b2.text(check['reason']):
            raise ValueError('Invalid coverage sufficiency screen')
        bases = {'resolved': {'comparison', 'not_applicable'}, 'needs_followup': {'unresolved'},
                 'unavailable': {'missing_records'}, 'not_applicable': {'not_applicable'}}
        if check['basis'] not in bases[status] or (check['basis'] == 'not_applicable' and check['code'] not in {'E15', 'E16'}):
            raise ValueError('Coverage sufficiency basis does not match its status/mechanism')
        if not isinstance(check['next_check'], str) or status == 'needs_followup' and not b2.text(check['next_check']):
            raise ValueError('A follow-up needs a concrete remaining comparison')
        if check['code'] in payload['unavailable_checks'] and status != 'unavailable':
            raise ValueError('Missing original evidence cannot be resolved by another question')
        earlier_answer = any(not p['abstained'] for p in payload.get('diagnostic_dialogue', []))
        if answer['abstained'] and not earlier_answer and status in {'resolved', 'not_applicable'}:
            raise ValueError('An abstention cannot resolve a mechanism')
        validate_answer(json.dumps({'answer': check['reason'], 'abstained': not check['evidence'],
                                     'evidence': check['evidence']}), payload['scoped_records'])
        if status in {'resolved', 'not_applicable'} and not check['evidence']:
            raise ValueError('A resolved observation requires source evidence')
        if status in {'resolved', 'not_applicable'}:
            contract = {**payload, 'required_evidence_sources': required_sources(check['code'], payload,
                        not_applicable=check['basis'] == 'not_applicable')}
            b2.validate_comparison_citations(check, contract)


def recover_screen(attempts, payload, answer):
    """Retain independently valid blind checks; failed checks remain open.

    Validation errors never become assertions that source logs are missing.
    This operates only on blind inputs/responses, without judge feedback.
    """
    accepted, audit = {}, {}
    for number, attempt in enumerate(attempts, 1):
        try:
            value = json.loads(attempt['raw'])
        except (ValueError, TypeError, KeyError):
            continue
        checks = value.get('checks') if isinstance(value, dict) else None
        if not isinstance(checks, list):
            continue
        for code in payload['codes']:
            matches = [c for c in checks if isinstance(c, dict) and c.get('code') == code]
            if len(matches) != 1:
                audit.setdefault(code, {})['validation_error'] = 'Missing or duplicate blind check'
                continue
            try:
                validate_screen({'checks': matches}, {**payload, 'codes': [code]}, answer)
            except (ValueError, TypeError, KeyError) as exc:
                audit.setdefault(code, {})['validation_error'] = str(exc)
                continue
            accepted[code] = matches[0]
            audit.setdefault(code, {})['accepted_from_attempt'] = number
    checks = []
    for code in payload['codes']:
        if code in accepted:
            checks.append(accepted[code])
            continue
        missing = payload['unavailable_checks'].get(code)
        audit.setdefault(code, {})['origin'] = 'administrative_unresolved_not_model_finding'
        checks.append({'code': code, 'status': 'unavailable' if missing else 'needs_followup',
            'basis': 'missing_records' if missing else 'unresolved',
            'reason': missing or 'The blind check failed validation; the available evidence has not been resolved.',
            'next_check': '' if missing else f'Reinspect {code} ({RUBRIC[code]["name"]}) using exact scoped citations and a distinct concrete comparison.',
            'evidence': []})
    return {'checks': checks}, audit


def run_case(case, runner, directory, *, strategy='dynamic', budget=6):
    stages = available_stages(case)
    if strategy not in {'dynamic', 'static'} or type(budget) is not int or not 1 <= budget <= 16:
        raise ValueError('Stage-adaptive coverage supports dynamic/static and a budget of 1-16')
    if budget < len(stages):
        raise ValueError(f'Reserve at least {len(stages)} questions for one base question per available stage')
    directory = Path(directory)
    path = directory / 'record.json'
    signature = b2.fingerprint({'case': case, 'settings': runner.model_settings, 'strategy': strategy,
        'budget': budget, 'access_policy': ACCESS_POLICY, 'interview_protocol': PROTOCOL})
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'input_signature': signature, 'query_id': case['query_id'], 'question': case['question'],
        'rag_answer': case['original_rag_answer'], 'conversation_history': case['conversation_history'],
        'generation_context': case.get('generation_context'), 'evidence_case': case,
        'conversation_id': case['conversation_id'], 'conversation_number': case.get('conversation_number'),
        'original_turn': case['original_turn'], 'source_method': case['source_method'], 'answer_mode': MODE,
        'fresh_retrieval': False, 'strategy': strategy, 'model_settings': runner.model_settings,
        'access_policy': ACCESS_POLICY, 'interview_protocol': PROTOCOL,
        'turns': [], 'review_decisions': [], 'locked_plans': {}, 'stage_progress': {},
        'failure_type_coverage': initial_stage_coverage(case), 'status': 'prepared'}
    if record['input_signature'] != signature:
        raise ValueError('Checkpoint protocol/settings/evidence differ; choose a new output directory')
    if record['status'] == 'complete':
        return record
    def save():
        _write_json(path, record)
    def planning(stage, kind, requested, latest):
        return {**stage_pack(case, stage), 'strategy': strategy, 'question_kind': kind,
            'requested_codes': requested, 'unavailable_checks': unavailable_checks(case, stage),
            'question_answer_focus': {'question': case['question'], 'rag_answer': case['original_rag_answer']},
            'previous_questions': [p['question'] for p in record['locked_plans'].values()],
            'previous_diagnostic_observations': [] if strategy == 'static' else blind_observations(record['turns']),
            'remaining_checks': [] if strategy == 'static' else latest}
    def plan_one(key, stage, kind, requested, latest):
        if key in record['locked_plans']:
            return record['locked_plans'][key]
        if key in record.get('failed_plans', []) or strategy == 'static' and record.get('static_planning_complete'):
            return None
        payload = planning(stage, kind, requested, latest)
        try:
            for _ in range(b2.MAX_DRAFTS):
                plan = runner.call_json('question_generation', PLAN, payload,
                    lambda v: validate_plan(v, case, payload, list(record['locked_plans'].values())))
                review = runner.call_json('question_review', REVIEW, {**payload, 'candidate': plan}, typed.validate_question_review)
                record['review_decisions'].append({**review, 'question': plan['question'], 'codes': plan['codes']})
                save()
                if review['accepted']:
                    plan = {**plan, 'review': review, 'stage': stage, 'question_kind': kind}
                    record['locked_plans'][key] = plan
                    save()
                    return plan
                payload['rejected_draft'] = {'plan': plan, 'review': review}
        except b2.InvalidDiagnosticOutput as exc:
            _write_json(directory / f'{key}_question_failure.json', {'error': str(exc), 'attempts': exc.attempts})
        record['diagnostics_partial'] = True
        record.setdefault('failed_plans', []).append(key)
        save()
        return None
    def ask(key, plan):
        turn = next((t for t in record['turns'] if t['plan_key'] == key), None)
        payload = {**stage_pack(case, plan['stage']), 'question': plan['question'],
                   'factual_target': plan['review']['factual_target']}
        if turn is None:
            failure = None
            try:
                answer = runner.call_json('record_answer', ANSWER, payload, lambda v: typed.validate_response(v, payload))
            except b2.InvalidDiagnosticOutput as exc:
                audit = key + '_answer_failure.json'
                _write_json(directory / audit, {'error': str(exc), 'attempts': exc.attempts})
                failure = {'origin': 'validator_abstention_not_model_answer', 'audit_file': audit}
                answer = {'answer': 'No valid diagnostic answer was obtained.', 'abstained': True, 'evidence': []}
                record['diagnostics_partial'] = True
            turn = {'plan_key': key, 'stage': plan['stage'], 'question_kind': plan['question_kind'],
                'question': plan['question'], 'response': answer['answer'], 'check_codes': plan['codes'],
                'check_type': 'stage_comparison', 'anchor': plan['anchor'], 'target_id': key,
                'evidence_scope': payload['scope'], 'execution': payload['execution'],
                'expected_information_gain': plan['purpose'], 'question_review': plan['review'],
                'category': 'claim_verification_questions' if plan['stage'] == 'Generation' else 'missing_information_questions',
                'rag_trace': {'answer': answer['answer'], 'abstained': answer['abstained'],
                    'answer_evidence': answer['evidence'], 'scoped_records': payload['scoped_records'],
                    'fresh_retrieval': False, 'pipeline_metadata': {'answer_model': runner.answer_model}}}
            if failure:
                turn['answer_validation_failure'] = failure
            record['turns'].append(turn)
            save()
        answer = {'answer': turn['response'], 'abstained': turn['rag_trace']['abstained'],
                  'evidence': turn['rag_trace']['answer_evidence']}
        if turn.get('answer_validation_failure'):
            turn['blind_screen'], turn['screen_validation'] = recover_screen([], {
                **payload, 'unavailable_checks': unavailable_checks(case, plan['stage'])}, answer)
            save()
            return turn
        if 'blind_screen' not in turn:
            screen_payload = {**payload, 'unavailable_checks': unavailable_checks(case, plan['stage']),
                'diagnostic_dialogue': blind_observations([t for t in record['turns'] if t['stage'] == plan['stage']]),
                'proposed_answer': answer}
            try:
                turn['blind_screen'] = runner.call_json('diagnostic_screen', SCREEN, screen_payload,
                    lambda v: validate_screen(v, screen_payload, answer))
            except b2.InvalidDiagnosticOutput as exc:
                turn['blind_screen'], turn['screen_validation'] = recover_screen(exc.attempts, screen_payload, answer)
                _write_json(directory / f'{key}_screen_failure.json', {'error': str(exc), 'attempts': exc.attempts,
                    'per_code_validation': turn['screen_validation']})
                record['diagnostics_partial'] = True
            save()
        return turn
    try:
        record.update(status='in_progress')
        record.pop('error', None)
        save()
        if strategy == 'static' and not record.get('static_planning_complete'):
            for n, stage in enumerate(stages):
                quota = budget // len(stages) + int(n < budget % len(stages))
                for i in range(quota):
                    plan_one(f'{stage}_{i + 1}', stage, 'base' if i == 0 else 'followup', list(STAGES[stage]), [])
            record['static_planning_complete'] = True
            save()
        for n, stage in enumerate(stages):
            if record['stage_progress'].get(stage, {}).get('finished'):
                continue
            progress = record['stage_progress'].setdefault(stage, {})
            if 'quota' not in progress:
                progress['quota'] = ((budget - len(record['turns'])) // (len(stages) - n)
                                     if strategy == 'dynamic' else
                                     budget // len(stages) + int(n < budget % len(stages)))
                save()
            latest = []
            for i in range(progress['quota']):
                pending = [c['code'] for c in latest if c['status'] == 'needs_followup']
                if i and strategy == 'dynamic' and not pending:
                    break
                key = f'{stage}_{i + 1}'
                plan = plan_one(key, stage, 'base' if i == 0 else 'followup',
                                pending if i and strategy == 'dynamic' else list(STAGES[stage]), latest)
                if plan is None:
                    progress['stop_reason'] = 'question_review_exhausted'
                    break
                turn = ask(key, plan)
                latest = turn['blind_screen']['checks']
            progress.update(finished=True, checks=latest)
            progress.setdefault('stop_reason', 'question_allocation_reached' if any(
                c['status'] == 'needs_followup' for c in latest) else 'no_further_answerable_check')
            save()
        # Evaluate only AFTER planning/answering/screening has ended in every stage.
        for stage in stages:
            if record['stage_progress'][stage].get('evaluated'):
                continue
            blocked = unavailable_checks(case, stage)
            codes = [c for c in STAGES[stage] if c not in blocked]
            turns = [(i, t) for i, t in enumerate(record['turns'], 1) if t['stage'] == stage]
            usable = [(i, t) for i, t in turns if not t['rag_trace']['abstained'] and not t.get('answer_validation_failure')]
            pack = stage_pack(case, stage, references=True)
            probes = [{'probe_id': f'probe_{i}', **blind_observations([t])[0], 'check_codes': t['check_codes']}
                      for i, t in usable]
            payload = {**pack, 'evaluation_codes': codes, 'diagnostic_probes': probes,
                       'unavailable_checks': blocked}
            def validate_judgment(value):
                b2.exact_keys(value, ('assessments',))
                if (not isinstance(value['assessments'], list) or any(not isinstance(v, dict) for v in value['assessments'])
                        or [v.get('code') for v in value['assessments']] != codes):
                    raise ValueError('Evaluate each eligible mechanism once in the supplied order')
                for item in value['assessments']:
                    validate_item(item, payload, probes)
            judgment = {'assessments': []}
            if codes and usable:
                try:
                    judgment = runner.call_json('record_verification', JUDGE, payload, validate_judgment)
                except b2.InvalidDiagnosticOutput as exc:
                    judgment, validation_audit = recover_valid_items(exc.attempts, payload, probes)
                    _write_json(directory / f'{stage}_judge_failure.json', {'error': str(exc), 'attempts': exc.attempts,
                        'per_code_validation': validation_audit, 'retained_codes': [v['code'] for v in judgment['assessments']]})
                    record['stage_progress'][stage]['review_validation'] = validation_audit
                    if len(judgment['assessments']) < len(codes):
                        record['diagnostics_partial'] = True
            for code in codes:
                item = next((v for v in judgment['assessments'] if v['code'] == code), None)
                error = record['stage_progress'][stage].get('review_validation', {}).get(code, {}).get('latest_validation_error')
                review = item['review'] if item else typed.unknown_review(code,
                    'No validated diagnostic type review was available.' + (f' Validation: {error}' if error else ''))
                ids = item['probe_ids'] if item else []
                entry = record['failure_type_coverage'][code]
                entry.update(result=review['finding']['result'], reason=review['finding']['reason'],
                    evidence=review['evidence'], probe_ids=ids, probe_id=ids[0] if ids else None)
                if code == 'E9':
                    entry['answerability_basis'] = review['finding']['answerability_basis']
                for i, turn in turns:
                    if f'probe_{i}' in ids:
                        turn.setdefault('type_reviews', {})[code] = review
            record['stage_progress'][stage]['evaluated'] = True
            save()
        for turn in record['turns']:
            reviews = turn.get('type_reviews', {})
            turn['evidence_verification'] = {'status': 'supported' if reviews and all(
                r['status'] == 'supported' for r in reviews.values()) else 'uncertain',
                'reason': 'Independent type reviews: ' + (', '.join(
                    c + '=' + r['finding']['result'] for c, r in reviews.items()) or 'No validated findings.'),
                'evidence': []}
        record['final_attribution'] = typed.final_result(record['failure_type_coverage'])
        record['final_attribution'].update(method='b2_stage_adaptive',
            judge_model=runner.model_settings.get('record_verification', {}).get('model', 'Not recorded'))
        record.update(status='complete', diagnostics_complete=True,
                      stop_reason='stage_interviews_finished', question_budget=budget)
        _write_json(directory / 'attribution.json', record['final_attribution'])
        save()
        return record
    except Exception as exc:
        record.update(status='error', error=f'{type(exc).__name__}: {exc}')
        save()
        raise
