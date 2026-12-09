"""MESEC step 0, resolver: the frozen v4 resolver with one changed rule (core need vs background).

Copied from evidence/conversation_scope.py (frozen, not edited). Only the carry-forward
rule changed: an earlier topic enters information_need only when the target turn
refers to it, needs it to be understood, or is governed by an explicit user
constraint/correction. Other earlier topics go to `background`, which is kept in the
audit (raw model output) but removed from the resolution given to later stages.
"""
import json

from error_classification.evidence_staged_method.evidence.fact_map import ask_record
from error_classification.evidence_staged_method.prompts.stage_schemas import obj, array, string, nullable, enum, schema
from error_classification.evidence_staged_method.evidence.question_hint import question_hint, INSTRUCTIONS as QUESTION_HINT_INSTRUCTIONS
from error_classification.evidence_staged_method.evidence import conversation_scope as frozen
from error_classification.ESEC.multi_turn.prompts import RESOLVER_INTRO, RESOLVER_CORE_RULE, RESOLVER_RULES

POLICY = 'mtrag_target_information_need_v5_core_need'
# Bound at import time: run.py later replaces conversation_scope.resolve_information_need with ours,
# so calling it through the module would recurse forever (bug seen in r2 on every first turn).
FROZEN_RESOLVE = frozen.resolve_information_need

def normalize(raw, case):
    record = frozen.normalize_resolution(raw, case)
    errors = list(record['validation_errors'])
    spans = frozen.history_spans(case)
    background = raw.get('background') if isinstance(raw, dict) else None
    if not isinstance(background, list):
        errors.append('background must be a list')
    else:
        for item in background:
            if (not isinstance(item, dict) or not isinstance(item.get('text'), str) or not item['text'].strip()
                    or item.get('history_ref') not in spans):
                errors.append('background items need text and an actual history_ref')
                break
    record.pop('background', None)  # never passed to later stages
    record['background_count'] = len(background) if isinstance(background, list) else 0
    record['policy'] = POLICY
    if errors != record['validation_errors']:
        record['validation_errors'] = errors
        record['status'] = 'incomplete'
    return record


def resolve_information_need(runner, case, max_passes=2):
    history = case.get('conversation_history') or []
    if not history:
        record, audit = FROZEN_RESOLVE(runner, case, max_passes)
        return dict(record, policy=POLICY, background_count=0), audit
    history_status = case.get('pipeline_metadata', {}).get('history_status', 'complete')
    spans = frozen.history_spans(case)
    user_refs = [key for key, span in spans.items() if span['role'] == 'user']
    shape = schema('target_information_need_v5', obj({
        'status': enum(['resolved', 'ambiguous', 'incomplete']), 'information_need': string(),
        'evidence': array(obj({'history_ref': enum(spans) if spans else string()})),
        'constraints': array(obj({'text': string(), 'history_ref': enum(user_refs) if user_refs else string()})),
        'corrections': array(obj({'text': string(), 'history_ref': enum(user_refs) if user_refs else string()})),
        'background': array(obj({'text': string(), 'history_ref': enum(spans) if spans else string()})),
        'ambiguity_basis': {'anyOf': [{'type': 'null'}, obj({'alternatives': array(string()), 'material_difference': string()})]},
        'reason': string(), 'uncertainty': nullable()}))
    shape['schema']['properties']['unresolved_terms'] = array(string())
    shape['schema']['required'].append('unresolved_terms')
    reference = frozen.reference_spans(case)
    if reference:
        old = shape['schema']['properties']['evidence']['items']
        shape['schema']['properties']['evidence']['items'] = {'anyOf': [old, obj({'reference_ref': enum(reference)})]}
    prompt = (
        RESOLVER_INTRO + RESOLVER_CORE_RULE + RESOLVER_RULES
        + QUESTION_HINT_INSTRUCTIONS + json.dumps({
            'target_question': case['original_question'], 'history_status': history_status,
            'rewritten_question_hint': question_hint(case),
            'history_spans': spans,
            **({'reference_answer_spans_evaluator_only': reference,
                'reference_policy': 'Use reference_ref to identify intended referents in the original reference conversation. '
                    'Previous generated answers may differ; do not silently substitute their entities for the intended reference entity. '
                    'Reference answers establish evaluator intent, not generator exposure or independently verified world truth.'}
               if reference else {})}, ensure_ascii=False))
    return ask_record(runner, 'multiturn_information_need_v5', prompt,
                      lambda raw: normalize(raw, case), max_passes=max_passes, response_schema=shape)
