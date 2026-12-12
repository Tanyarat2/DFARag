"""Run evidence-only E1-E16 attribution by default; retain explicit historical modes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from . import evidence_prompts as prompts
from .api_client import client_options
from .dynamic_followup_q import DiagnosticModelRunner
from .json_io import write_json as _write_json
from .evidence_inputs import classifier_input, evidence_scopes, load_evidence_cases
from .observed_evidence import ACCESS_POLICY, observed_case
from .model_defaults import DEFAULT_MODEL, REASONING_EFFORTS, reasoning_effort_for
from .saved_context import validate_answer
from .stage_evidence import EXPERIMENT_SCOPES, UPSTREAM_SCOPES, experiment_findings
from .evidence_routing import (finding_kind, validate_finding, selection_gate,
                               SELECTION_TO_RETRIEVAL, retrieval_finding, routing_state)

MODE = 'reference_assisted_record_diagnostics'
CATEGORIES = {'claim_verification_questions', 'missing_information_questions'}
CHECK_TYPES = {'claim_support', 'turn_alignment', 'requested_omission',
               'evidence_interpretation', 'timeline', 'numerical', 'evidence_availability',
               'retrieval_coverage', 'retrieval_relevance', 'selection_retention', 'selection_precision'}
MAX_DRAFTS = 3
LEGACY_DRAFT_ERROR = 'Question drafts exhausted independent review; diagnostic work remains partial'
RECOVERABLE_IMPLEMENTATIONS = {'376b5f81889bf3d20c11e648dcf48de584258ceca55f7db9d7efc0dc86477fe4'}
VERIFICATION_RECOVERABLE_IMPLEMENTATIONS = {'88e54c4231879455cd3b3b17b8b99392364f5572b84bc9c49b0ab82e263ef50e'}
ANSWER_RECOVERABLE_IMPLEMENTATIONS = {'8edcde881e119057479601496ab79a3ff1973fadc316cb36a79e0c4a922537f0'}
COVERAGE_DISPATCH_RECOVERABLE_IMPLEMENTATIONS = {'3f374e7011ad210617c6f92257e256bb87e9823bcfe2142890c244f70296ea9a'}


class InvalidDiagnosticOutput(ValueError):
    """Only exhausted model-output validation; transport/service errors stay errors."""
    def __init__(self, role, attempts):
        self.role, self.attempts = role, attempts
        super().__init__(f'{role} output invalid after one repair: {attempts[-1]["validation_error"]}')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_manifest_compatibility(path, current):
    """Permit known recovery-only upgrades, with all experimental settings unchanged."""
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved == current:
        return False
    old_hash = saved.get('implementation_sha256')
    if (old_hash not in RECOVERABLE_IMPLEMENTATIONS | VERIFICATION_RECOVERABLE_IMPLEMENTATIONS | ANSWER_RECOVERABLE_IMPLEMENTATIONS | COVERAGE_DISPATCH_RECOVERABLE_IMPLEMENTATIONS
            or saved != dict(current, implementation_sha256=old_hash)):
        raise ValueError('Saved evidence/settings/implementation differ; use a new --output-dir')
    audit_path = path.with_name('compatibility_history.json')
    history = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() else []
    history.append({'time_utc': datetime.now(timezone.utc).isoformat(), 'previous_manifest': saved,
                    'new_implementation_sha256': current['implementation_sha256'],
                    'reason': ('Added an opt-in all-types dispatcher; targeted-run prompts, evidence, '
                               'validation, budgets and completed results are unchanged.'
                               if old_hash in COVERAGE_DISPATCH_RECOVERABLE_IMPLEMENTATIONS else
                               'Recovery-only update: add exact-copy answer repair guidance and audited '
                               'administrative abstention after invalid answer replies. No quote matching or '
                               'evidence rule is relaxed; prompts, inputs, models, budget, classifier and '
                               'completed cases unchanged.' if old_hash in ANSWER_RECOVERABLE_IMPLEMENTATIONS else
                               'Recovery-only update: improve evidence-repair feedback and retain invalid '
                               'verifier output as uncertain after bounded repair. No evidence rule is relaxed; '
                               'prompts, inputs, models, budget, classifier and completed cases unchanged.'
                               if old_hash in VERIFICATION_RECOVERABLE_IMPLEMENTATIONS else
                               'Recovery-only update: retain accepted probes after draft-review exhaustion; '
                               'prompts, inputs, models, budget, classifier and completed cases unchanged.')})
    _write_json(audit_path, history)
    _write_json(path, current)
    return True


def mark_review_exhausted(record, budget):
    """A bounded review failure ends the interview partially, not the whole attribution run."""
    record['diagnostics_complete'] = True
    record['diagnostics_partial'] = True
    record['stop_reason'] = 'question_review_exhausted'
    record['termination_reason'] = 'draft_review_exhausted'
    record.setdefault('diagnostic_limitations', []).append(
        'No next question or stopping proposal was accepted within the drafting budget. '
        'Unresolved diagnostic targets remain; this was not a reviewer-approved stop.')
    record['draft_review_exhaustion'] = {
        'max_drafts': MAX_DRAFTS, 'accepted_probes_retained': len(record['turns']),
        'unused_probe_budget': max(0, budget - len(record['turns'])),
        'reviewer_approved_stop': False,
        'review_decision_indices': list(range(max(0, len(record['review_decisions']) - MAX_DRAFTS),
                                             len(record['review_decisions'])))}


def text(value):
    return isinstance(value, str) and bool(value.strip())


def exact_keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('Expected exactly these fields: ' + ', '.join(keys))


def validate_assessment(value):
    exact_keys(value, ('targets', 'limitations'))
    if not isinstance(value['targets'], list) or len(value['targets']) > 6:
        raise ValueError('Provide at most six material targets')
    if not isinstance(value['limitations'], list) or not all(text(v) for v in value['limitations']):
        raise ValueError('limitations must be a list of nonempty strings')
    ids = set()
    for target in value['targets']:
        exact_keys(target, ('target_id', 'requirement', 'why_material', 'uncertainty'))
        if not all(text(v) for v in target.values()) or target['target_id'] in ids:
            raise ValueError('Each target needs nonempty fields and a unique ID')
        ids.add(target['target_id'])


def validate_plan(value, case, assessment, previous, *, allow_stop=True, strategy='dynamic'):
    if isinstance(value, dict) and value.get('stop') is True and allow_stop:
        exact_keys(value, ('stop', 'reason'))
        if not text(value['reason']):
            raise ValueError('Stopping needs a reason')
        return
    exact_keys(value, ('stop', 'reason', 'target_id', 'scope', 'category', 'check_type', 'anchor', 'question',
                       'factual_target', 'expected_information_gain'))
    if value['stop'] is not False or not all(text(v) for k, v in value.items() if k not in {'stop', 'anchor'}):
        raise ValueError('A question requires stop=false and nonempty text fields')
    if value['check_type'] not in CHECK_TYPES:
        raise ValueError('Unknown diagnostic check type')
    anchor = value['anchor']
    exact_keys(anchor, ('source', 'quote'))
    if (anchor['source'] not in {'question', 'original_rag_answer'} or not text(anchor['quote'])
            or anchor['quote'] not in case[anchor['source']]):
        raise ValueError('Anchor must quote the original question or RAG answer exactly; never a gold label/reference')
    if value['check_type'] == 'turn_alignment' and value['scope'] != 'turn_alignment':
        raise ValueError('Turn alignment must compare the current question, history and original answer')
    if value['check_type'] == 'claim_support' and value['scope'] != 'answer_support':
        raise ValueError('Claim support must compare the original claim with selected context in answer_support')
    if value['check_type'] == 'requested_omission' and value['scope'] != 'answer_support':
        raise ValueError('Omission checks need original answer and selected evidence together in answer_support')
    if value['check_type'] in {'retrieval_coverage', 'retrieval_relevance'} and value['scope'] not in {'retrieval_review', 'experiment_retrieval'}:
        raise ValueError('Retrieval checks require a named candidate-pool review scope')
    if value['check_type'] in {'selection_retention', 'selection_precision'} and value['scope'] not in {'selection_review', 'experiment_selection'}:
        raise ValueError('Selection checks require a paired before/after review scope')
    if value['target_id'] not in {t['target_id'] for t in assessment['targets']}:
        raise ValueError('Unknown target ID')
    scopes = evidence_scopes(observed_case(case))
    if value['scope'] in {'reference_answer', 'reference_documents'}:
        raise ValueError('References are evaluator-only, unavailable to the diagnostic interview')
    if value['scope'] not in scopes or scopes[value['scope']] is None:
        raise ValueError('Cannot investigate a missing evidence scope')
    if value['category'] not in CATEGORIES:
        raise ValueError('Unknown question category')
    if value['scope'] in SELECTION_TO_RETRIEVAL and strategy == 'dynamic':
        ready, reason = selection_gate(previous, value['target_id'], value['scope'])
        if not ready:
            raise ValueError(reason)
    for old in previous:
        old_scope = old.get('scope', old.get('evidence_scope'))
        if old.get('target_id') == value['target_id'] and old_scope == value['scope']:
            raise ValueError('This target/scope pair was already investigated')
        if old.get('question', '').strip().casefold() == value['question'].strip().casefold():
            raise ValueError('Repeated diagnostic question')


def validate_review(value):
    exact_keys(value, ('accepted', 'reason', 'factual_target'))
    if type(value['accepted']) is not bool or not text(value['reason']) or not isinstance(value['factual_target'], str):
        raise ValueError('Invalid question review')


def required_comparison_sources(payload):
    """Share the unchanged citation requirements with the validator and repair helper."""
    records = payload['scoped_records']
    if payload.get('coverage_protocol') == 'all_types_v1':
        return set(payload['required_evidence_sources'])
    required = set()
    if payload['scope'] == 'answer_support':
        required.add('original_answer')
        if any(p.get('source') == 'selected_context' for p in records):
            required.add('selected_context')
    elif payload['scope'] == 'turn_alignment':
        required.update(('original_question', 'original_answer'))
    elif payload['scope'] in UPSTREAM_SCOPES:
        required.add('original_question')
        before = 'experiment_retrieved' if payload['scope'] in EXPERIMENT_SCOPES else 'retrieved_candidates'
        after = 'experiment_selected' if payload['scope'] in EXPERIMENT_SCOPES else 'selected_context'
        # Empty recorded lists can be observed; null scopes cannot be queried.
        for source in (before, after) if payload['scope'] in {'selection_review', 'experiment_selection'} else (before,):
            if any(p.get('source') == source for p in records):
                required.add(source)
        if payload.get('check_type') == 'retrieval_coverage' and any(p.get('source') == 'reference_documents' for p in records):
            required.add('reference_documents')
    return required


def validate_comparison_citations(value, payload):
    """An original assertion cannot serve as its own evidence of factual support."""
    quoted_ids = {str(c['chunk_id']) for c in value['evidence']}
    sources = {p.get('source') for p in payload['scoped_records'] if str(p['chunk_id']) in quoted_ids}
    required = required_comparison_sources(payload)
    if required - sources:
        raise ValueError('Comparison needs quotes from distinct original sources; missing: '
                         + ', '.join(sorted(required - sources)))


def verification_repair_contract(payload):
    """Give the repair model exact source/ID guidance without supplying a verdict."""
    by_source = {}
    for record in payload['scoped_records']:
        by_source.setdefault(record.get('source', payload['scope']), []).append(str(record['chunk_id']))
    return {'required_sources_for_supported_comparison': ([] if 'evaluation_codes' in payload else
                                                          sorted(required_comparison_sources(payload))),
            'per_code_citation_contracts': payload.get('citation_contracts', {}),
            'allowed_record_ids_by_source': by_source,
            'candidate_citations_to_check': (payload.get('proposed_answer', {}).get('evidence', [])
                or [c for p in payload.get('diagnostic_probes', []) for c in p.get('evidence', [])]),
            'response_shape': ('Preserve the assessments array and each code/probe_ids/review object.'
                               if 'evaluation_codes' in payload else 'Preserve the single-review schema.'),
            'rules': 'Every quote must match its scoped record. proposed_answer is not a citeable source. '
                     'Candidate citations are leads, not independently verified support. '
                     'Retain all required source citations when repairing; do not fix one omission by dropping another. '
                     'Return uncertain with no asserted finding if support cannot be verified.'}


def answer_repair_contract(payload, invalid):
    """Point to exact source text; never rewrite a model quote into accepted evidence."""
    records = {str(p['chunk_id']): p for p in payload['scoped_records']}
    citations = invalid.get('evidence') if isinstance(invalid, dict) else None
    bad = []
    for citation in citations if isinstance(citations, list) else []:
        if not isinstance(citation, dict):
            continue
        cid, quote = str(citation.get('chunk_id')), citation.get('quote')
        record = records.get(cid)
        if record is None or not isinstance(quote, str) or not quote or quote not in record['text']:
            bad.append({'chunk_id': cid, 'exact_source_text': record['text'] if record else None})
    return {'required_sources_for_substantive_comparison': sorted(required_comparison_sources(payload)),
            'allowed_record_ids': list(records), 'invalid_citation_sources': bad,
            'rules': 'Copy a short contiguous exact substring from its supplied source. Preserve repeated '
                     'spaces, line breaks and punctuation; do not combine separate sentences or insert ellipses. '
                     'A shorter exact quote is allowed if it still supports the diagnostic answer. '
                     'Unknown IDs cannot be cited. Return abstained=true and evidence=[] if a supported '
                     'answer with exact citations cannot be supplied. Never guess or invent evidence.'}


def uncertain_verification(payload, reason=None):
    """Administrative uncertainty after invalid replies, not a synthetic model verdict."""
    reason = reason or 'Verifier output failed evidence/schema validation after one repair; no verified conclusion was accepted.'
    result = {'status': 'uncertain', 'reason': reason, 'evidence': []}
    kind = finding_kind(payload['scope'])
    if kind == 'alignment':
        result['finding'] = {'kind': kind, 'requested_information': payload['material_requirement'],
                             'answered_information': 'Not established because verifier output was invalid.',
                             'relationship': 'unclear', 'acknowledges_followup': False, 'reason': reason}
    elif kind:
        result['finding'] = {'kind': kind, 'coverage': 'unknown', 'useful_passage_ids': [],
                             'missing_information': 'A valid independent evidence review is unavailable.', 'reason': reason}
    return result


def validate_scoped_answer(value, payload):
    validate_answer(json.dumps(value), payload['scoped_records'])
    if not value['abstained']:
        validate_comparison_citations(value, payload)


def validate_verification(value, answer, records, payload=None):
    keys = ('status', 'reason', 'evidence')
    if payload and finding_kind(payload['scope']):
        keys += ('finding',)
    exact_keys(value, keys)
    if value['status'] not in {'supported', 'unsupported', 'uncertain'} or not text(value['reason']):
        raise ValueError('Invalid evidence verification')
    validate_answer(json.dumps({'answer': value['reason'], 'abstained': value['status'] == 'uncertain',
                               'evidence': value['evidence']}), records)
    if answer['abstained'] and value['status'] != 'uncertain':
        raise ValueError('An abstention remains uncertain, not established absence')
    if value['status'] == 'supported' and payload is not None:
        validate_comparison_citations(value, payload)
    if payload is not None:
        validate_finding(value, payload)


class EvidenceGuidedRunner(DiagnosticModelRunner):
    """Share OpenRouter routing/usage with B2 and adapt the existing classifier API."""
    def __init__(self, client, question_model, review_model, answer_model, classifier_model,
                 *, reasoning_effort=None, output=None):
        super().__init__(client, question_model, review_model, reasoning_effort=reasoning_effort)
        self.answer_model, self.model = answer_model, classifier_model
        roles = [
            ('evidence_assessment', review_model, 2400, prompts.ASSESS_PROMPT),
            ('question_generation', question_model, 2400, prompts.PLAN_PROMPT + prompts.STATIC_PROMPT),
            ('question_review', review_model, 1600, prompts.REVIEW_PROMPT),
            ('record_answer', answer_model, 2400, prompts.ANSWER_PROMPT),
            ('record_verification', review_model, 2000, prompts.VERIFY_PROMPT),
            ('final_attribution', classifier_model, 8192, 'existing evidence-first E1–E16 classifier'),
        ]
        self.model_settings = {role: {'model': model, 'max_completion_tokens': limit,
            'reasoning_effort': reasoning_effort_for(model, reasoning_effort),
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()} for role, model, limit, prompt in roles}
        self.usage = {role: {'api_calls': 0, 'api_errors': 0, 'prompt_tokens': 0,
                            'completion_tokens': 0, 'total_tokens': 0, 'response_models': []}
                      for role in self.model_settings}
        self.output = Path(output) if output else None
        cache = self.output / 'request_cache.json' if self.output else None
        self.cache = json.loads(cache.read_text(encoding='utf-8')) if cache and cache.exists() else {}

    def _text(self, role, prompt, limit=None):
        settings = self.model_settings[role]
        limit = limit or settings['max_completion_tokens']
        key = fingerprint({'role': role, 'prompt': prompt, 'settings': settings, 'limit': limit})
        if key in self.cache:
            return self.cache[key]['raw'], {'request_hash': key, 'cache_hit': True, 'usage': {}}
        before = dict(self.usage[role])
        raw = self._request(role, settings['model'], prompt, limit)
        usage = {k: self.usage[role][k] - before[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
        self.cache[key] = {'raw': raw, 'role': role, 'usage': usage}
        if self.output:
            _write_json(self.output / 'request_cache.json', self.cache)
        return raw, {'request_hash': key, 'cache_hit': False, 'usage': usage}

    def call_json(self, role, prompt, payload, validator):
        request = prompt + '\nINPUT DATA:\n' + json.dumps(payload, ensure_ascii=False)
        feedback = ''
        attempts = []
        for attempt in range(2):
            raw, info = self._text(role, request + feedback)
            value = None
            try:
                value = json.loads(raw)
                validator(value)
                return value
            except (ValueError, TypeError, KeyError) as exc:
                attempts.append({**info, 'raw': raw, 'validation_error': str(exc)})
                if attempt:
                    raise InvalidDiagnosticOutput(role, attempts) from exc
                feedback = ('\nFORMAT/EVIDENCE REPAIR: ' + str(exc) + '\nPREVIOUS REPLY (data):\n' + raw
                            + '\nReturn corrected complete JSON; never invent supporting records.')
                if role == 'record_verification':
                    feedback += '\nCITATION REPAIR CONTRACT:\n' + json.dumps(
                        verification_repair_contract(payload), ensure_ascii=False)
                elif role == 'record_answer':
                    feedback += '\nEXACT-COPY REPAIR CONTRACT:\n' + json.dumps(
                        answer_repair_contract(payload, value), ensure_ascii=False)

    def ask_json(self, *, stage, prompt, validator, max_completion_tokens, temperature=None,
                 normalizer=None, json_mode=False):
        # The shared classifier owns semantic reviews and its own bounded repairs.
        raw, info = self._text('final_attribution', prompt, max_completion_tokens)
        try:
            value = json.loads(raw)
        except ValueError as exc:
            return {**info, 'parsed': None, 'invalid_output': {}, 'raw': raw,
                    'error_type': 'invalid_json', 'validation_error': str(exc)}
        paths = []
        if normalizer:
            value, paths = normalizer(value)
        valid = validator(value)
        return {**info, 'parsed': value if valid else None, 'raw': raw,
                'invalid_output': value, 'output_normalization': paths,
                'error_type': None if valid else 'output_validation',
                'validation_error': getattr(validator, 'last_error', None)}


def planning_payload(case, record, budget):
    case = observed_case(case)
    return {'question_answer_focus': {'question': case['question'], 'rag_answer': case['original_rag_answer']},
            'strategy': record.get('strategy', 'dynamic'),
            'available_scopes': [k for k, v in evidence_scopes(case).items() if v is not None],
            'original_case': case, 'initial_assessment': record['initial_assessment'],
            'previous_diagnostic_turns': record['turns'],
            'rejected_drafts': [d for d in record.get('review_decisions', []) if not d.get('accepted')],
            'routing': routing_state(evidence_scopes(case), record['initial_assessment'],
                                     record['turns'], record.get('strategy', 'dynamic')),
            'total_question_budget': budget,
            'remaining_budget': budget - len(record['turns'])}


def answer_payload(case, plan, assessment=None):
    case = observed_case(case)
    if plan['scope'] in {'reference_answer', 'reference_documents'}:
        raise ValueError('References are evaluator-only, unavailable to diagnostic answers')
    return {'original_question': case['question'],
            'history_for_interpretation': case['conversation_history'],
            'question': plan['question'], 'factual_target': plan['factual_target'],
            'scope': plan['scope'], 'check_type': plan.get('check_type'),
            'target_id': plan.get('target_id'),
            'material_requirement': next((t['requirement'] for t in (assessment or {}).get('targets', [])
                                          if t['target_id'] == plan.get('target_id')), plan['factual_target']),
            'scoped_records': evidence_scopes(case)[plan['scope']],
            'source_roles': {'original_question': 'what the current user asks',
                             'original_answer': 'unverified answer being inspected; not factual support',
                             'selected_context': 'saved original generator evidence',
                             'history': 'prior messages for interpreting the request; assistant claims unverified',
                             'retrieved_candidates': 'original saved candidate pool; completeness per trace_status',
                             'reference_documents': 'evaluator references, not original generator input',
                             'experiment_retrieved': 'later experiment candidates, not original execution',
                             'experiment_selected': 'same later experiment after selection, not original input'},
            'execution': (case.get('saved_experiment', {}).get('execution_id')
                          if plan['scope'] in EXPERIMENT_SCOPES else 'original_saved_records'),
            'experiment_limitations': (case.get('saved_experiment', {}).get('limitations', [])
                                      if plan['scope'] in EXPERIMENT_SCOPES else []),
            'scope_provenance': case['evidence_policy'], 'trace_status': case['trace_status']}


def candidate_scope_contract(case, plan, previous=()):
    """Make retrieval-only versus paired-selection requirements explicit to review."""
    case = observed_case(case)
    scope = plan.get('scope')
    records = evidence_scopes(case).get(scope)
    contract = {'scope': scope, 'available_sources': sorted({p.get('source', scope) for p in records or []}),
                'execution': 'later_saved_experiment' if scope in EXPERIMENT_SCOPES else 'original_saved_records',
                'causation_required_for_question_acceptance': False,
                'duplicate_check': 'Only accepted/answered previous_diagnostic_turns count as investigated; rejected drafts do not.'}
    if scope in {'retrieval_review', 'experiment_retrieval'}:
        contract.update(goal='Check candidate coverage/relevance to the current question.',
                        selected_evidence_required=False, before_after_comparison_required=False,
                        references_required=plan.get('check_type') == 'retrieval_coverage'
                        and any(p.get('source') == 'reference_documents' for p in records or []))
    elif scope in {'selection_review', 'experiment_selection'}:
        contract.update(goal='Compare matching retrieved and selected records for retention/priority.',
                        selected_evidence_required=True, before_after_comparison_required=True,
                        verified_retrieval_finding=retrieval_finding(previous, plan.get('target_id'), scope))
    return contract


def assessment_payload(case):
    """Identify original information needs before inspecting a separate experiment."""
    case = observed_case(case)
    result = {k: v for k, v in case.items() if k not in {'saved_experiment', 'stage_audit'}}
    result['available_upstream_scopes'] = [k for k, v in evidence_scopes(case).items()
                                           if k in UPSTREAM_SCOPES and v is not None]
    return result


def classify_record(case, turns, runner, strategy, directory):
    from failure_classification.errorclassification import FailureClassifier
    prepared = classifier_input(case, turns)
    record_path = directory / 'record.json'
    if record_path.exists():
        saved = json.loads(record_path.read_text(encoding='utf-8'))
        prepared['diagnostic_interview'] = {
            'partial': bool(saved.get('diagnostics_partial')),
            'accepted_probes': len(prepared['probe_observations']),
            'later_experiment_probes_excluded': sum(t.get('evidence_scope') in EXPERIMENT_SCOPES for t in turns),
            'unverified_probe_answers_excluded': sum(
                t.get('evidence_scope') not in EXPERIMENT_SCOPES
                and (t.get('evidence_verification') or {}).get('status') != 'supported' for t in turns),
            'stop_reason': saved.get('stop_reason'), 'limitations': saved.get('diagnostic_limitations', [])}
    _write_json(directory / 'classification_input.json', prepared)
    result, audit = FailureClassifier(runner, method={'dynamic': 'b2', 'static': 'b1', 'none': 'b0'}[strategy],
                                      max_passes=2, max_failures=16).classify(prepared)
    _write_json(directory / 'attribution_audit.json', audit)
    _write_json(directory / 'attribution.json', result)
    return result


def run_case(case, runner, directory, *, strategy='dynamic', budget=3, classifier=classify_record):
    if strategy not in {'dynamic', 'static', 'none'} or type(budget) is not int or not 1 <= budget <= 6:
        raise ValueError('Use dynamic/static/none and a budget from 1 to 6')
    directory = Path(directory)
    path = directory / 'record.json'
    evaluation_case = case
    case = observed_case(case)
    signature = fingerprint({'case': evaluation_case, 'settings': runner.model_settings, 'strategy': strategy,
                             'budget': budget, 'access_policy': ACCESS_POLICY})
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'input_signature': signature, 'query_id': case['query_id'], 'question': case['question'],
        'rag_answer': case['original_rag_answer'], 'conversation_history': case['conversation_history'],
        'generation_context': case.get('generation_context'), 'context_provenance': case.get('context_provenance'),
        'evidence_case': evaluation_case, 'access_policy': ACCESS_POLICY, 'conversation_id': case['conversation_id'],
        'conversation_number': case.get('conversation_number'), 'original_turn': case['original_turn'],
        'source_method': case['source_method'], 'answer_mode': MODE, 'fresh_retrieval': False,
        'strategy': strategy, 'model_settings': runner.model_settings, 'turns': [],
        'review_decisions': [], 'status': 'prepared'}
    if record.get('input_signature') != signature:
        raise ValueError('Checkpoint evidence/settings differ; choose a new output directory')
    if record['status'] == 'complete':
        return record
    rejected = record.get('review_decisions', [])[-MAX_DRAFTS:]
    if (record.get('error') == 'ValueError: ' + LEGACY_DRAFT_ERROR and not record.get('pending_question')
            and len(rejected) == MAX_DRAFTS and all(d.get('accepted') is False for d in rejected)):
        # This exact older failure already consumed the drafting budget. Resume
        # at attribution; do not replay cached rejections or charge for new probes.
        mark_review_exhausted(record, budget)

    def save():
        _write_json(path, record)

    def review(plan, payload):
        decision = runner.call_json('question_review', prompts.REVIEW_PROMPT,
                                    {**payload, 'candidate': plan,
                                     'candidate_scope_contract': candidate_scope_contract(
                                         case, plan, payload.get('previous_diagnostic_turns', []))}, validate_review)
        if not plan.get('stop') and decision['accepted'] and not text(decision['factual_target']):
            raise ValueError('Accepted question review needs a specific factual target')
        record['review_decisions'].append({**decision, 'question': plan.get('question'),
                                           'stop': plan.get('stop', False), 'candidate': plan})
        save()
        return decision

    def verify_pending():
        for probe_number, turn in enumerate(record['turns'], 1):
            if 'evidence_verification' in turn:
                continue
            payload = answer_payload(case, {'question': turn['question'], 'scope': turn['evidence_scope'],
                                           'target_id': turn['target_id'],
                                           'check_type': turn.get('check_type'),
                                           'factual_target': turn['question_review']['factual_target']},
                                     record.get('initial_assessment'))
            answer = {'answer': turn['response'], 'abstained': turn['rag_trace']['abstained'],
                      'evidence': turn['rag_trace']['answer_evidence']}
            try:
                turn['evidence_verification'] = runner.call_json(
                    'record_verification', prompts.VERIFY_PROMPT, {**payload, 'proposed_answer': answer},
                    lambda v: validate_verification(v, answer, payload['scoped_records'], payload))
            except InvalidDiagnosticOutput as exc:
                if exc.role != 'record_verification':
                    raise
                probe_id = f'probe_{probe_number}'
                audit = {'origin': 'validator_fallback_not_model_verdict', 'probe_id': probe_id,
                         'error': str(exc), 'attempts': exc.attempts}
                _write_json(directory / f'{probe_id}_verification_failure.json', audit)
                fallback = uncertain_verification(payload)
                validate_verification(fallback, answer, payload['scoped_records'], payload)
                turn['evidence_verification'] = fallback
                turn['verification_validation_failure'] = {
                    'origin': audit['origin'], 'error': str(exc),
                    'audit_file': f'{probe_id}_verification_failure.json'}
                record['diagnostics_partial'] = True
                record.setdefault('diagnostic_limitations', []).append(
                    f'{probe_id}: independent verification failed output validation; '
                    'this answer remains uncertain and cannot support attribution or routing.')
            record['routing_ledger'] = routing_state(evidence_scopes(case),
                record.get('initial_assessment', {}), record['turns'], strategy)
            save()

    try:
        record['status'] = 'in_progress'
        record.pop('error', None)
        save()
        if strategy != 'none' and 'initial_assessment' not in record:
            record['initial_assessment'] = runner.call_json(
                'evidence_assessment', prompts.ASSESS_PROMPT, assessment_payload(case), validate_assessment)
            save()
        if strategy == 'static' and 'static_questions' not in record:
            payload = planning_payload(case, record, budget)
            # Static generation AND question reviews finish before answering any probe.
            payload['previous_diagnostic_turns'] = []

            def validate_static(value):
                exact_keys(value, ('questions', 'reason'))
                if not isinstance(value['questions'], list) or len(value['questions']) > budget or not text(value['reason']):
                    raise ValueError('Invalid static plan/budget')
                prior = []
                for plan in value['questions']:
                    validate_plan(plan, case, record['initial_assessment'], prior, allow_stop=False, strategy='static')
                    prior.append(plan)

            if 'static_draft' not in record:
                record['static_draft'] = runner.call_json('question_generation', prompts.STATIC_PROMPT, payload, validate_static)
                save()
            questions = []
            for plan in record['static_draft']['questions']:
                decision = review(plan, {**payload, 'previous_diagnostic_turns': questions})
                if decision['accepted']:
                    questions.append({**plan, 'review': decision})
            record['static_questions'] = questions
            record['stop_reason'] = record['static_draft']['reason']
            save()

        while strategy != 'none' and not record.get('diagnostics_complete'):
            verify_pending()
            if len(record['turns']) >= budget:
                record['stop_reason'] = 'question_budget_reached'
                break
            if 'pending_question' not in record:
                if strategy == 'static':
                    if len(record['turns']) >= len(record['static_questions']):
                        break
                    record['pending_question'] = record['static_questions'][len(record['turns'])]
                else:
                    payload = planning_payload(case, record, budget)
                    for _ in range(MAX_DRAFTS):
                        plan = runner.call_json('question_generation', prompts.PLAN_PROMPT, payload,
                            lambda v: validate_plan(v, case, record['initial_assessment'], record['turns']))
                        decision = review(plan, payload)
                        if decision['accepted']:
                            if plan['stop']:
                                record['stop_reason'] = plan['reason']
                                record['diagnostics_complete'] = True
                            else:
                                record['pending_question'] = {**plan, 'review': decision}
                            break
                        payload['rejected_draft'] = {'candidate': plan, 'review': decision}
                        payload['rejected_drafts'] = [d for d in record['review_decisions'] if not d.get('accepted')]
                    else:
                        mark_review_exhausted(record, budget)
                save()
            if record.get('diagnostics_complete'):
                break
            plan = record['pending_question']
            payload = answer_payload(case, plan, record.get('initial_assessment'))
            answer_failure = None
            try:
                answer = runner.call_json('record_answer', prompts.ANSWER_PROMPT, payload,
                                          lambda v: validate_scoped_answer(v, payload))
            except InvalidDiagnosticOutput as exc:
                if exc.role != 'record_answer':
                    raise
                probe_id = f'probe_{len(record["turns"]) + 1}'
                audit_file = f'{probe_id}_answer_failure.json'
                _write_json(directory / audit_file, {
                    'origin': 'validator_abstention_not_model_answer', 'probe_id': probe_id,
                    'error': str(exc), 'attempts': exc.attempts})
                answer_failure = {'origin': 'validator_abstention_not_model_answer',
                                  'error': str(exc), 'audit_file': audit_file}
                answer = {'answer': 'No validated diagnostic answer was obtained: both replies failed citation/schema validation.',
                          'abstained': True, 'evidence': []}
                validate_scoped_answer(answer, payload)
                record['diagnostics_partial'] = True
                record.setdefault('diagnostic_limitations', []).append(
                    f'{probe_id}: diagnostic answer failed validation; administrative abstention '
                    'recorded. No answer finding is accepted and no verifier call is made for it.')
            turn = {'category': plan['category'], 'question': plan['question'], 'response': answer['answer'],
                    'target_id': plan['target_id'], 'evidence_scope': plan['scope'],
                    'execution': payload['execution'],
                    'check_type': plan['check_type'], 'anchor': plan['anchor'],
                    'expected_information_gain': plan['expected_information_gain'],
                    'question_review': {**plan['review'], 'stop': False},
                    'rag_trace': {'answer': answer['answer'], 'abstained': answer['abstained'],
                                  'answer_evidence': answer['evidence'], 'answer_mode': MODE,
                                  'evidence_scope': plan['scope'], 'fresh_retrieval': False,
                                  'scoped_records': payload['scoped_records'],
                                  'pipeline_metadata': {'answer_model': runner.answer_model,
                                      'note': 'New record analyst output, not an original RAG execution.'}}}
            if answer_failure:
                turn['answer_validation_failure'] = answer_failure
                turn['rag_trace']['answer_origin'] = answer_failure['origin']
                # There is no valid model answer to verify. Record administrative
                # uncertainty without spending another call or inventing a finding.
                turn['evidence_verification'] = uncertain_verification(payload,
                    'Diagnostic answer failed citation/schema validation after one repair; no usable model answer was accepted.')
                validate_verification(turn['evidence_verification'], answer, payload['scoped_records'], payload)
            record['turns'].append(turn)
            del record['pending_question']
            save()
            verify_pending()
        verify_pending()
        record['diagnostics_complete'] = True
        record.setdefault('stop_reason', 'no_probe_baseline' if strategy == 'none' else 'planned_checks_finished')
        record['routing_ledger'] = routing_state(evidence_scopes(case),
            record.get('initial_assessment', {}), record['turns'], strategy)
        if 'stage_audit' in case:
            record['stage_audit'] = evaluation_case['stage_audit']
            record['saved_experiment_findings'] = experiment_findings(evaluation_case, record['turns'])
        save()
        if 'final_attribution' not in record:
            record['final_attribution'] = classifier(evaluation_case, record['turns'], runner, strategy, directory)
            save()
        record['status'] = 'complete'
        save()
        return record
    except Exception as exc:
        record['status'] = 'error'
        record['error'] = f'{type(exc).__name__}: {exc}'
        save()
        raise


def collect_results(output, cases, strategy, budget=None):
    """Keep existing full results when a checkpoint is missing; never silently shrink a run."""
    previous = {}
    flat = output / 'diagnostic_results.json'
    grouped = output / 'conversations.json'
    if flat.exists():
        for row in json.loads(flat.read_text(encoding='utf-8')):
            previous[row['query_id']] = row
    if grouped.exists():
        for group in json.loads(grouped.read_text(encoding='utf-8')):
            for row in group['failed_turns']:
                previous.setdefault(row['query_id'], row)
    records = []
    reused = []
    missing = []
    for i, case in enumerate(cases, 1):
        path = output / 'cases' / f'case_{i:03d}' / 'record.json'
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            if row.get('query_id') != case['query_id']:
                raise ValueError(f'Checkpoint belongs to a different case: {path}')
            records.append(row)
        else:
            missing.append(case['query_id'])
            if case['query_id'] in previous:
                row = previous[case['query_id']]
                budgets = [budget] if budget is not None else range(1, 7)
                if not any(row.get('input_signature') == fingerprint({
                        'case': case, 'settings': row.get('model_settings'), 'strategy': strategy, 'budget': size,
                        **({'access_policy': row['access_policy']} if row.get('access_policy') else {}),
                        **({'interview_protocol': row['interview_protocol']} if row.get('interview_protocol') else {})})
                           for size in budgets):
                    raise ValueError('Saved aggregate differs from the selected evidence/settings/budget; refusing to overwrite it')
                records.append(row)
                reused.append(case['query_id'])
    _write_json(output / 'diagnostic_results.json', records)
    mode = records[0].get('answer_mode', MODE) if records else MODE
    groups = [{'conversation_id': cid, 'answer_mode': mode, 'fresh_retrieval': False,
               'failed_turns': [r for r in records if r['conversation_id'] == cid]}
              for cid in dict.fromkeys(r['conversation_id'] for r in records)]
    _write_json(output / 'conversations.json', groups)
    _write_json(output / 'qa_results.json', [{
        'query_id': r['query_id'], 'conversation_id': r['conversation_id'], 'original_turn': r['original_turn'],
        'access_policy': r.get('access_policy', 'legacy_reference_assisted'),
        'original_question': r['question'], 'original_rag_answer': r['rag_answer'], 'status': r['status'],
        'diagnostics_partial': bool(r.get('diagnostics_partial')),
        'stop_reason': r.get('stop_reason'), 'termination_reason': r.get('termination_reason'),
        'diagnostic_limitations': r.get('diagnostic_limitations', []),
        'routing_ledger': r.get('routing_ledger'),
        'failure_type_coverage': r.get('failure_type_coverage'),
        'interview_protocol': r.get('interview_protocol'), 'stage_progress': r.get('stage_progress'),
        'questions': [{'question': t['question'], 'answer': t['response'], 'scope': t['evidence_scope'],
                       'expected_information_gain': t['expected_information_gain'],
                       'verification': t.get('evidence_verification'),
                       'answer_validation_failure': t.get('answer_validation_failure'),
                       'verification_validation_failure': t.get('verification_validation_failure')} for t in r['turns']],
        'final_attribution': r.get('final_attribution'),
        'stage_audit': r.get('stage_audit'),
        'saved_experiment_findings': r.get('saved_experiment_findings')} for r in records])
    _write_json(output / 'summary.json', {
        'mode': mode, 'strategy': strategy,
        'reference_access': ('evaluator only' if records and all(r.get('access_policy') == ACCESS_POLICY for r in records)
                             else 'legacy reference-assisted; consult individual records'), 'fresh_retrieval': False,
        'selected_conversations': len({r['conversation_id'] for r in cases}), 'selected_failed_turns': len(cases),
        'recorded_cases': len(records), 'completed_cases': sum(r['status'] == 'complete' for r in records),
        'missing_case_checkpoints': missing, 'cases_preserved_from_aggregate': reused,
        'completed_probes': sum(len(r['turns']) for r in records),
        'answer_validation_failures': sum(bool(t.get('answer_validation_failure')) for r in records for t in r['turns']),
        'errors': sum(r['status'] == 'error' for r in records),
        'partial_diagnostics_cases': sum(bool(r.get('diagnostics_partial')) for r in records),
        'verification_validation_failures': sum(bool(t.get('verification_validation_failure'))
                                                for r in records for t in r['turns']),
        'original_retrieval_missing': sum(r.get('original_retrieved_candidates') is None for r in cases),
        'limitation': 'Reference-assisted record diagnosis; not live RAG testing. '
                      'Classifier record checks do not independently establish semantic correctness. '
                      'Human-held-out evaluation is needed to compare attribution accuracy.'})
    return records


def run_manifest(source, cases, model_settings, *, strategy, budget, include_saved_experiment):
    """One manifest construction path for normal runs and audited cache recovery."""
    from failure_classification.errorclassification.taxonomy.labels import TAXONOMY_REVISION
    classifier_root = Path(__file__).resolve().parents[2] / 'failure_classification' / 'errorclassification'
    return {'mode': MODE, 'strategy': strategy, 'max_questions': budget,
            'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'inputs_sha256': fingerprint(cases), 'model_settings': model_settings,
            'taxonomy_revision': TAXONOMY_REVISION,
            'classifier_sha256': fingerprint({p.relative_to(classifier_root).as_posix(): p.read_text(encoding='utf-8')
                                              for p in classifier_root.rglob('*.py')}),
            'implementation_sha256': fingerprint({name: Path(__file__).with_name(name).read_text(encoding='utf-8')
                for name in ('evidence_guided.py', 'evidence_inputs.py', 'evidence_prompts.py',
                             'stage_evidence.py', 'evidence_routing.py', 'observed_evidence.py')}),
            'diagnostic_protocol': 'conditional_evidence_v1', 'include_saved_experiment': include_saved_experiment,
            'selection': [c['query_id'] for c in cases], 'fresh_retrieval': False,
            'gold_access': 'final evaluator only', 'access_policy': ACCESS_POLICY,
            'human_failure_labels': 'excluded'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--conversations', type=int, default=3)
    parser.add_argument('--conversation-id', action='append')
    parser.add_argument('--strategy', choices=('dynamic', 'static', 'none'), default='dynamic')
    parser.add_argument('--coverage', choices=('targeted', 'all-types', 'stage-adaptive', 'requirement-probes', 'evidence-only'),
                        default='evidence-only', help='Default: evidence-only (no role can use gold); other modes retain their historical protocols')
    parser.add_argument('--max-questions', type=int, choices=range(1, 17))
    parser.add_argument('--include-saved-experiment', action='store_true',
                        help='Add separate later-experiment retrieval/selection reviews; never original-answer causal evidence')
    parser.add_argument('--model', default=os.environ.get('DYNAMIC_QUESTION_MODEL', DEFAULT_MODEL))
    parser.add_argument('--review-model', default=os.environ.get('DYNAMIC_REVIEW_MODEL'))
    parser.add_argument('--answer-model', default=os.environ.get('DYNAMIC_ANSWER_MODEL'))
    parser.add_argument('--classifier-model', default=os.environ.get('DYNAMIC_CLASSIFIER_MODEL'))
    parser.add_argument('--reasoning-effort', choices=REASONING_EFFORTS, default=os.environ.get('DYNAMIC_REASONING_EFFORT'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    args.max_questions = args.max_questions or {
        'all-types': 16, 'stage-adaptive': 6, 'targeted': 3, 'requirement-probes': 9, 'evidence-only': 9}[args.coverage]
    if args.coverage in {'requirement-probes', 'evidence-only'}:
        from .evidence_only import main_from_args
        try:
            return main_from_args(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.coverage in {'all-types', 'stage-adaptive'}:
        from .type_coverage import main_from_args
        try:
            return main_from_args(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.max_questions > 6:
        parser.error('Targeted coverage permits at most six questions; use --coverage all-types for full taxonomy coverage')
    try:
        cases = load_evidence_cases(args.input, args.conversations, args.conversation_id,
                                    include_saved_experiment=args.include_saved_experiment)
        output = args.output_dir
        runner = EvidenceGuidedRunner(None, args.model, args.review_model or args.model,
            args.answer_model or args.model, args.classifier_model or args.review_model or args.model,
            reasoning_effort=args.reasoning_effort, output=output)
        manifest = run_manifest(args.input, cases, runner.model_settings, strategy=args.strategy,
                                budget=args.max_questions, include_saved_experiment=args.include_saved_experiment)
        manifest_path = output / 'manifest.json'
        if check_manifest_compatibility(manifest_path, manifest):
            print('Applied compatible recovery update. Existing completed results and accepted probes will be reused.')
        if output.exists() and any(output.iterdir()) and not manifest_path.exists():
            raise ValueError('Output directory belongs to a different run; choose a new --output-dir')
        _write_json(manifest_path, manifest)
        _write_json(output / 'inputs.json', cases)
        _write_json(output / 'model_settings.json', runner.model_settings)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(f'Prepared {len(cases)} failed turns; references separated; '
              f'original retrieval missing for {sum(c["original_retrieved_candidates"] is None for c in cases)}. No API calls.')
        return
    try:
        options = client_options()
    except ValueError as exc:
        parser.error(str(exc))
    from openai import OpenAI
    usage_path = output / 'usage_attempts.json'
    usage = json.loads(usage_path.read_text(encoding='utf-8')) if usage_path.exists() else []
    usage.append(runner.usage)
    runner.on_usage = lambda _: _write_json(usage_path, usage)
    with OpenAI(**options) as client:
        runner.client = client
        try:
            for i, case in enumerate(cases, 1):
                record = run_case(case, runner, output / 'cases' / f'case_{i:03d}',
                                  strategy=args.strategy, budget=args.max_questions)
                print(f'{case["query_id"]}: {len(record["turns"])} probes; '
                      f'attribution={record["final_attribution"].get("attribution_status", "unknown")}; '
                      f'interview={"partial" if record.get("diagnostics_partial") else "finished"} '
                      f'({record.get("stop_reason", "unknown")})')
                collect_results(output, cases, args.strategy, args.max_questions)
        finally:
            _write_json(usage_path, usage)
            records = collect_results(output, cases, args.strategy, args.max_questions)
            if records:
                from .build_viewer import build_report
                build_report(output, args.input)
    print(f'Open {output / "viewer.html"}. Final classifier results are in qa_results.json and cases/*/attribution.json.')


if __name__ == '__main__':
    main()
