"""Assess generator-input sufficiency for E10–E16 independently of gold-based E9."""
import copy
from error_classification.evidence_staged_method.evidence.assessment import generation_evidence_catalog
from error_classification.evidence_staged_method.validation.validator import check_citation

ANSWERABILITY_POLICY = 'actual_generator_input_sufficiency_v1'
STATUSES = ('answerable', 'unanswerable', 'unknown')
BEHAVIORS = ('answered', 'abstained', 'partial_with_limitation', 'unknown')
PLACEHOLDERS = {'case-specific assessment', 'case-specific explanation', 'specific evidence-based observation',
                'brief finding', 'evidence-based finding', 'specific observation', 'todo', 'tbd', 'unknown'}


def meaningful(text):
    return isinstance(text, str) and bool(text.strip()) and text.strip().lower().rstrip('.') not in PLACEHOLDERS


def normalize_assessment(raw, case):
    result = copy.deepcopy(raw) if isinstance(raw, dict) else {}
    catalog = generation_evidence_catalog(case)
    if 'answer' in catalog:
        for alias in ('original_rag_answer', 'rag_answer_final', 'evaluated_rag_answer_NOT_A_SOURCE'):
            catalog[alias] = catalog['answer']
    if case.get('generation_context') is not None:
        catalog['generation_context'] = {'source': 'generation_context', 'item_id': None,
            'quote': None, 'observation': 'Explicit selection of the full supplied generator-context collection'}
    for requirement in result.get('requirements', []) if isinstance(result.get('requirements'), list) else []:
        if not isinstance(requirement, dict) or not isinstance(requirement.get('evidence'), list):
            continue
        requirement['evidence'] = [copy.deepcopy(catalog[e]) if isinstance(e, str) and e in catalog else e
                                   for e in requirement['evidence']]
        # The exact assertion/limitation is already an explicit selection of
        # original-answer text. Do not require a redundant second citation.
        for key in ('answer_assertion', 'limitation_quote'):
            quote = requirement.get(key)
            if isinstance(quote, str) and quote.strip() and quote in case.get('original_rag_answer', ''):
                citation = {'source': 'original_rag_answer', 'item_id': None, 'quote': quote,
                            'observation': f'Exact {key} selected by the first-stage assessor'}
                if not any(isinstance(e, dict) and e.get('source') == 'original_rag_answer' and e.get('quote') == quote
                           for e in requirement['evidence']):
                    requirement['evidence'].append(citation)
    return result


def assessment_errors(record, case, *, validate_evidence=True, require_supporting_fact=False):
    errors = []
    requirements = record.get('requirements') if isinstance(record, dict) else None
    if not isinstance(requirements, list) or not requirements:
        return ['Identify at least one actual question requirement']
    for i, item in enumerate(requirements):
        prefix = f'Requirement {i + 1}: '
        if not isinstance(item, dict):
            errors.append(prefix + 'must be an object')
            continue
        if not meaningful(item.get('requirement')) or not meaningful(item.get('reason')):
            errors.append(prefix + 'supply an actual requirement and a case-specific reason; placeholders are invalid')
        trace = str(case.get('trace_status', {}).get('generation_context', '')).lower()
        if item.get('answerability') == 'unanswerable' and trace.startswith(('partial', 'missing')):
            errors.append(prefix + 'incomplete generator-context records cannot establish unanswerability')
        if item.get('answerability') not in STATUSES:
            errors.append(prefix + 'answerability must be answerable, unanswerable or unknown')
        if item.get('answerability') == 'answerable' and (require_supporting_fact or 'supporting_fact' in item):
            fact = item.get('supporting_fact')
            source_quotes = [e.get('quote') for key, e in generation_evidence_catalog(case).items() if key != 'answer']
            if not isinstance(fact, str) or not fact.strip() or not any(isinstance(q, str) and fact in q for q in source_quotes):
                errors.append(prefix + 'answerable requires supporting_fact: an exact source passage establishing the requested fact; absence of a mention does not prove a negative answer')
        if item.get('response_behavior') not in BEHAVIORS:
            errors.append(prefix + 'response_behavior is invalid')
        if not isinstance(item.get('acknowledged_limitation'), bool):
            errors.append(prefix + 'acknowledged_limitation must be boolean')
        limitation = item.get('limitation_quote')
        if item.get('acknowledged_limitation') or item.get('response_behavior') in ('abstained', 'partial_with_limitation'):
            if (not item.get('acknowledged_limitation') or not isinstance(limitation, str)
                    or not limitation.strip() or limitation not in case.get('original_rag_answer', '')):
                errors.append(prefix + 'abstention/limitation requires an exact limitation_quote from the evaluated RAG answer')
        assertion = item.get('answer_assertion')
        if item.get('response_behavior') == 'answered':
            if (not isinstance(assertion, str) or not assertion.strip()
                    or assertion not in case.get('original_rag_answer', '')):
                errors.append(prefix + 'answered requires an exact original-answer assertion')
        elif assertion is not None and (not isinstance(assertion, str) or assertion not in case.get('original_rag_answer', '')):
            errors.append(prefix + 'answer_assertion must be an exact original substring or null')
        if not validate_evidence:
            continue
        evidence = item.get('evidence')
        valid = []
        if not isinstance(evidence, list) or not evidence:
            errors.append(prefix + 'select actual generator-input and answer evidence')
        else:
            for citation in evidence:
                error = check_citation(citation, case)
                if error:
                    errors.append(prefix + error)
                else:
                    valid.append(citation)
        if not any(e.get('source') in ('generation_context', 'generation_history') for e in valid):
            errors.append(prefix + 'actual generator-input evidence is required')
        if not any(e.get('source') == 'original_rag_answer' and e.get('quote') for e in valid):
            errors.append(prefix + 'actual original-answer evidence is required')
        inputs = [e for e in valid if e.get('source') in ('generation_context', 'generation_history')]
        if item.get('answerability') == 'answerable' and not any(e.get('quote') for e in inputs):
            errors.append(prefix + 'answerability needs an actual supporting input passage, not the RAG assertion')
        from ..evidence.history_evidence import enabled, support_present
        if enabled(case) and item.get('answerability') == 'answerable' and not support_present(case, inputs):
            errors.append(prefix + 'answerability needs usable support from verified generator input, not an unverified historical origin')
        if item.get('answerability') == 'unanswerable':
            for source in ('generation_context', 'generation_history'):
                supplied = [e for e in generation_evidence_catalog(case).values() if e['source'] == source]
                whole = any(e['source'] == source and e['item_id'] is None and e['quote'] is None for e in inputs)
                missing = [e['item_id'] for e in supplied if not whole and not any(
                    c['source'] == source and c['item_id'] == e['item_id'] for c in inputs)]
                if missing:
                    errors.append(prefix + f'inspect the entire input before declaring unanswerable; missing {source} records: {missing}')

    return errors


def unknown_assessment(reason, errors=None):
    return {'policy': ANSWERABILITY_POLICY, 'status': 'needs_review', 'answerability': 'unknown',
            'response_behavior': 'unknown', 'reason': reason, 'requirements': [],
            'validation_errors': errors or [], 'semantic_correctness_verified': False}


def finalize_assessment(raw, case, *, require_supporting_fact=False):
    record = normalize_assessment(raw, case)
    errors = assessment_errors(record, case, require_supporting_fact=require_supporting_fact)
    if errors:
        return unknown_assessment('The generator-input sufficiency assessment did not pass its evidence/format checks', errors)
    statuses = [r['answerability'] for r in record['requirements']]
    overall = ('unknown' if 'unknown' in statuses else 'partially_answerable'
               if len(set(statuses)) > 1 else statuses[0])
    behaviors = [r['response_behavior'] for r in record['requirements']]
    behavior = behaviors[0] if len(set(behaviors)) == 1 else ('unknown' if 'unknown' in behaviors else 'partial_with_limitation')
    return dict(record, policy=ANSWERABILITY_POLICY, status='completed', answerability=overall,
                response_behavior=behavior, validation_errors=[], semantic_correctness_verified=False)


