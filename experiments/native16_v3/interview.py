"""Static precommitment versus adaptive interviewing with a shared verifier."""
import copy
import time
from common import BUDGET, digest, read, require, write
from contracts import (catalog, fairness_contract, intent_input, planning_packet,
    validate_intent, validate_question, validate_review, validate_scope)
from contracts import preserve_question_scope
from prompts import INTENT, PLAN, REVIEW, SCOPE, FRESH, pack
from api import ContractError


def get_intent(case, model):
    sources = {k: v for k, v in catalog(case).items()
               if v['source'] in ('original_question', 'conversation_history')}
    return model.ask('intent', 'shared_intent', pack(INTENT, dict(intent_input(case), source_catalog=sources)),
        lambda value: validate_intent(value, case), tokens=4000, repairs=2)


def next_question(case, intent, previous, observations, arm, model):
    feedback = ''
    for attempt in range(3):
        packet = planning_packet(case, intent, previous, observations, arm)
        packet['repair_feedback'] = feedback
        packet['mode'] = ('Precommit the complete question list before any probe execution; previous_questions are planned questions only.'
            if arm == 'b1' else 'Select the next question from previous diagnostic observations, whose factual claims remain fallible.')
        try:
            candidate = model.ask('planning', f'question_{len(previous)+1}_try_{attempt}',
                pack(PLAN, packet), lambda value: validate_question(preserve_question_scope(value, intent), intent, case, previous, allow_initial_stop=(arm == 'b2')), tokens=2500, repairs=0)
            if candidate.get('stop'):
                return candidate
            review = model.ask('question_review', f'review_{len(previous)+1}_try_{attempt}',
                pack(REVIEW, dict(packet, candidate=candidate)), lambda value: validate_review(value, candidate),
                tokens=2000, repairs=1)
            if review['accepted']:
                return dict(candidate, question_review=review)
            feedback = dict(review, repair_rule='For category_only/wording preserve the SAME requirement and factual target; for off_intent return to the core requirement map.')
        except ContractError as error:
            feedback = str(error)
    if previous:
        return {'stop': True, 'reason': 'bounded_drafting_exhausted_with_valid_nonempty_plan',
            'coverage_complete': False, 'unresolved_planning_feedback': feedback}
    raise ContractError('No valid material question after bounded drafting/review; last feedback: ' + str(feedback))


def static_plan(case, intent, model, path):
    identity = digest([case, intent, 'b1_precommit_v3', BUDGET])
    if path.exists():
        plan = read(path)
        require(plan['input_sha256'] == identity, 'Static plan input changed')
        require(plan.get('frozen_before_first_probe') is True, 'Static plan was not precommitted')
        require(plan.get('question_list_sha256') == digest(plan.get('questions')), 'Static plan content changed')
        return plan
    questions = []
    reason = 'question_budget_exhausted'
    limitation = None
    for _ in range(BUDGET['max_answered_probes']):
        candidate = next_question(case, intent, questions, [], 'b1', model)
        if candidate.get('stop'):
            reason = candidate['reason']
            limitation = candidate.get('unresolved_planning_feedback')
            break
        questions.append(candidate)
    require(questions, 'Static plan has no accepted question')
    plan = {'input_sha256': identity, 'questions': questions, 'reason': reason,
        'frozen_before_first_probe': True, 'frozen_at_unix': time.time(),
        'question_list_sha256': digest(questions), 'observed_probe_answers': 0}
    if limitation:
        plan.update(coverage_complete=False, unresolved_planning_feedback=limitation)
    write(path, plan)
    return plan


def compact_observations(turns):
    return [{'probe_id': t['probe_id'], 'target_requirement_id': t['target_requirement_id'],
        'question': t['question'], 'response_excerpt': t['response'][:5000],
        'response_excerpt_truncated': len(t['response']) > 5000,
        'scope_checks': t.get('scope_checks'), 'fresh_answer_check': t.get('fresh_answer_check')}
        for t in turns]


def scope_sources(case, scope):
    fields = {'context': {'generation_context', 'generation_history'},
              'retrieved': {'retrieved_candidates', 'generation_history'},
              'answer': {'original_rag_answer'}}[scope]
    return {k: v for k, v in catalog(case).items() if v['source'] in fields}


def verify_turn(turn, case, intent, model, save):
    checks = turn.setdefault('scope_checks', {})
    for scope in ('context', 'retrieved', 'answer'):
        if scope in checks:
            continue
        sources = scope_sources(case, scope)
        if not sources:
            checks[scope] = {'status': 'unknown', 'answer': '', 'reason': 'Original snapshot unavailable',
                             'citations': [], 'validated_citations': []}
        else:
            try:
                checks[scope] = model.ask('original_scope', turn['probe_id'] + '_' + scope,
                    pack(SCOPE, {'question': turn['question'], 'intent': intent, 'scope': scope,
                        'source_catalog': sources, 'trace_status': case.get('trace_status', {})}),
                    lambda value: validate_scope(value, sources), tokens=2200, repairs=1)
            except ContractError as error:
                checks[scope] = {'status': 'unknown', 'answer': '', 'reason': 'Scoped verifier did not pass its evidence contract.',
                    'citations': [], 'validation_error': str(error), 'validation_passed': False}
        checks[scope]['snapshot_sha256'] = digest(sources)
        save()
    if 'fresh_answer_check' not in turn:
        sources = {f'fresh_{i}': {'source': 'fresh_generation_context', 'item_id': p.get('chunk_id', p.get('id')),
                    'text': p['text'], 'role': None}
                   for i, p in enumerate(turn['rag_trace'].get('generation_context') or [], 1)}
        if sources:
            try:
                turn['fresh_answer_check'] = model.ask('fresh_verification', turn['probe_id'] + '_fresh',
                    pack(FRESH, {'question': turn['question'], 'native_answer': turn['response'], 'source_catalog': sources}),
                    lambda value: validate_scope(value, sources), tokens=2200, repairs=1)
            except ContractError as error:
                turn['fresh_answer_check'] = {'status': 'unknown', 'answer': '',
                    'reason': 'Fresh-answer verifier failed its evidence contract; native answer remains unverified.',
                    'citations': [], 'validation_error': str(error), 'validation_passed': False}
        else:
            turn['fresh_answer_check'] = {'status': 'unknown', 'answer': '', 'reason': 'Fresh generator context unavailable', 'citations': []}
        save()
    turn['verification_complete'] = True
    turn['verification_status'] = ('needs_review' if any(v.get('validation_passed') is False
        for v in [*checks.values(), turn['fresh_answer_check']]) else 'completed')
    save()


def interview(case, native_meta, intent, arm, folder, model, answerer_factory, progress=None):
    path = folder / 'diagnostic_results.json'
    identity = digest([case, native_meta, intent, arm, fairness_contract(case, intent)])
    if path.exists():
        record, = read(path)
        require(record.get('input_sha256') == identity, 'Interview fingerprint changed')
        if record.get('status') == 'complete':
            validate_completed(record)
            if record.get('original_evidence_only_stop'):
                validate_question(record['original_evidence_only_stop'], intent, case, [], allow_initial_stop=(arm == 'b2'))
            if arm == 'b1':
                plan = static_plan(case, intent, model, folder / 'static_plan.json')
                require(record.get('static_plan_sha256') == plan['question_list_sha256'], 'Static plan changed after execution')
                require(plan['frozen_at_unix'] <= record['first_probe_started_at_unix'], 'Static plan was not frozen before native execution')
            return record
    else:
        record = {'query_id': native_meta['query_id'], 'question': case['original_question'],
            'rag_answer': case['original_rag_answer'], 'conversation_history': case.get('conversation_history', []),
            'generation_context': case.get('generation_context'), 'input_sha256': identity,
            'condition': arm, 'intent': intent, 'fairness_contract': fairness_contract(case, intent),
            'turns': [], 'status': 'in_progress', 'min_questions': 1, 'max_questions': 6}
    save = lambda: write(path, [record])
    save()
    plan = static_plan(case, intent, model, folder / 'static_plan.json') if arm == 'b1' else None
    if plan:
        require(not record['turns'] or record.get('static_plan_sha256') == plan['question_list_sha256'], 'Static plan changed after execution')
        record['static_plan_sha256'] = plan['question_list_sha256']
        if plan.get('coverage_complete') is False:
            record.update(coverage_complete=False, unresolved_planning_feedback=plan.get('unresolved_planning_feedback'))
        save()
    answerer = answerer_factory()
    for turn in record['turns']:
        verify_turn(turn, case, intent, model, save)
    while len(record['turns']) < BUDGET['max_answered_probes']:
        number = len(record['turns'])
        candidate = record.get('pending_question')
        if candidate is None:
            if arm == 'b1':
                if number == len(plan['questions']):
                    record['termination_reason'] = plan['reason']
                    break
                candidate = copy.deepcopy(plan['questions'][number])
            else:
                previous = [t['candidate'] for t in record['turns']]
                candidate = next_question(case, intent, previous, compact_observations(record['turns']), arm, model)
                if candidate.get('stop'):
                    record['termination_reason'] = candidate['reason']
                    if not record['turns']:
                        record['original_evidence_only_stop'] = copy.deepcopy(candidate)
                        record['min_questions'] = 0
                    if candidate.get('coverage_complete') is False:
                        record.update(coverage_complete=False, unresolved_planning_feedback=candidate.get('unresolved_planning_feedback'))
                    break
            record['pending_question'] = candidate
            save()
        if progress:
            progress(phase='native_probe', probe=number+1)
        print(f'{arm.upper()} {native_meta["conversation_number"]} Q{number+1}: {candidate["question"]}', flush=True)
        record.setdefault('first_probe_started_at_unix', time.time())
        save()
        result = answerer(candidate['question'])
        require(isinstance(result, dict) and isinstance(result.get('answer'), str) and result['answer'].strip(), 'Native answer must be nonempty')
        turn = {'probe_id': f'probe_{number+1:03d}', 'question': candidate['question'],
            'response': result['answer'], 'category': candidate['category'],
            'target_requirement_id': candidate['target_requirement_id'],
            'question_review': candidate['question_review'], 'candidate': candidate,
            'rag_trace': result, 'verification_complete': False}
        record['turns'].append(turn)
        record.pop('pending_question', None)
        save()
        if progress:
            progress(phase='scoped_verification', probe=number+1)
        verify_turn(turn, case, intent, model, save)
    record.update(status='complete', interview_complete=True, answered_probe_count=len(record['turns']))
    record.setdefault('termination_reason', 'question_budget_exhausted')
    validate_completed(record)
    save()
    return record


def validate_completed(record):
    turns = record.get('turns', [])
    initial_stop = record.get('original_evidence_only_stop')
    if not turns and record.get('condition') == 'b2' and initial_stop:
        require(initial_stop.get('stop_basis') == 'original_answer_fully_supported'
                and initial_stop.get('requirement_support') and initial_stop.get('reason'),
                'Initial stop needs saved original evidence support')
        require(not record.get('pending_question'), 'Initial stop has a pending question')
    else:
        require(1 <= len(turns) <= 6 and not record.get('pending_question'), 'Interview minimum/maximum or pending answer invalid')
    for turn in record['turns']:
        require(turn.get('response', '').strip() and turn.get('question_review', {}).get('accepted') is True,
            'A counted probe needs an answer and accepted review')
        require(turn.get('verification_complete') is True and set(turn.get('scope_checks', {})) == {'context', 'retrieved', 'answer'}
            and 'fresh_answer_check' in turn, 'Every counted probe requires scoped and fresh verification')
