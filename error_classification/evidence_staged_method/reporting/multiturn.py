"""MTRAG detection-only reporting; no causal ranking or model calls."""
import copy

from ..taxonomy.labels import CODE_TO_STAGE


def policy_diagnostics(case):
    """Report annotation/threshold limits without changing label policies."""
    from ..answerability.assessor import gold_answerability, answerability_basis
    from ..validation.validator import gold_document_coverage, reranking_document_metrics
    coverage = gold_document_coverage(case)
    metrics = reranking_document_metrics(case)
    recorded = case.get('pipeline_metadata', {}).get('recorded_answerability')
    legacy = gold_answerability(case.get('gold_answer'))
    effective = answerability_basis(case)
    known = metrics['status'] != 'unknown'
    required = metrics['required_top_k_gold_documents']
    return {'policy_changed': False,
        'E8': {'required_distinct_documents': required,
            'recorded_gold_document_count': len(coverage['gold_document_ids']),
            'retrieved_gold_document_count': len(metrics['retrieved_gold_document_ids']),
            'feasible_given_recorded_gold': len(coverage['gold_document_ids']) >= required if coverage['gold_document_ids'] else None,
            'feasible_given_retrieved_gold': len(metrics['retrieved_gold_document_ids']) >= required if known else None,
            'reason': 'E8 requires min(2, retrieved gold documents) in the top three, and no retrieved gold is not E8; its flag alone does not prove a selection-caused answer defect.'},
        'E9': {'recorded_answerability': recorded, 'legacy_gold_answerability': legacy,
            'effective_answerability': effective,
            'annotation_policy_mismatch': effective.get('conflict') is not None or
                recorded == 'UNANSWERABLE' and effective['answerability'] != 'unanswerable',
            'reason': 'Verified current-task metadata takes precedence; dataset unanswerability does not prove corpus absence or automatically assign E9. This diagnostic never emits a label.'}}


def _has_unresolved_checks(result, errors):
    return bool(errors or result.get('assessment_availability') or result.get('unresolved_generation_claim_ids')
                or result.get('conversation_resolution', {}).get('status', 'resolved') != 'resolved'
                or any(c.get('status') == 'unknown' for c in result.get('label_assessments', {}).values()))


def finalize_detection(result):
    """Expose every independently accepted finding without requiring a main.

    Semantic label assessments and threshold diagnostics retain their separate
    origins. The existing stage aggregator supplies their already computed union.
    Compatibility primary fields remain null and explicitly not requested.
    """
    labels = list(result.get('all_supported_failures', result.get('supported_failures', [])))
    errors = {stage: values for stage, values in result.get('stage_validation_errors', {}).items()
              if values and stage != 'primary_selection'}
    context = result.get('conversation_resolution') or {}
    context_errors = context.get('validation_errors') or []
    if context_errors:
        errors['conversation_resolution'] = list(context_errors)
    if result.get('max_failures') != 16:
        result['requested_max_failures'] = result.get('max_failures')
    result['max_failures'] = 16
    state = ('supported_findings_with_unresolved_checks' if _has_unresolved_checks(result, errors) else 'supported_findings') if labels else 'unresolved'
    result.update(analysis_goal='multi_label_failure_detection', primary_failure=None,
        primary_stage=None, generation_primary_proposal=None,
        primary_assessment={'failure': None, 'stage': None, 'status': 'not_requested',
            'reason': 'MTRAG reports independent failures without selecting a main cause.'},
        primary_selection={'status': 'not_requested', 'validation_errors': [],
            'reason': 'MTRAG does not request primary selection.'},
        primary_selection_audit=[], primary_selection_requests=0,
        failure_cause_status='not_requested', attribution_status='not_requested',
        failures=labels, selection_mode='all_supported_failures_no_primary',
        final_detection={'status': state, 'failures': labels,
            'semantic_failures': list(result.get('supported_failures', [])),
            'pipeline_threshold_failures': list(result.get('pipeline_failures', [])),
            'semantic_correctness_verified': False,
            'generation_format_valid': not any(errors.get(k) for k in ('generation', 'answer_sources', 'claim_verification')),
            'context_status': context.get('status', 'unknown'),
            'context_validation_errors': list(context_errors),
            'technical_errors': copy.deepcopy(errors),
            'technical_validation_passed': not errors,
            'unavailable_assessments': copy.deepcopy(result.get('assessment_availability', {})),
            'technical_assessment_complete': not errors and context.get('status') == 'resolved'
                and not result.get('unresolved_generation_claim_ids') and not result.get('generation_skipped_reason')},
        final_attribution={'status': 'not_requested', 'primary_failure': None,
            'reason': 'No main failure is selected for MTRAG.', 'semantic_correctness_verified': False})
    if 'validation' in result:
        result['validation']['primary'] = copy.deepcopy(result['primary_assessment'])
    if 'model_prediction' in result:
        result['model_prediction'].update(primary_failure=None, primary_reason='Not requested for MTRAG.')
    for code, item in result.get('failure_explanations', {}).items():
        item['selected'] = code in labels
    for entries in result.get('stage_explanations', {}).values():
        for code, item in entries.items():
            item['selected'] = code in labels
    return result


def detection_view(result):
    """Read-only projection of saved findings, preserving the original run."""
    labels = [code for code in CODE_TO_STAGE if code in set(result.get('all_supported_failures',
        result.get('supported_failures', []))) | set(result.get('pipeline_failures', []))]
    errors = {stage: copy.deepcopy(values) for stage, values in result.get('stage_validation_errors', {}).items()
              if values and stage != 'primary_selection'}
    if result.get('conversation_resolution', {}).get('validation_errors'):
        errors['conversation_resolution'] = copy.deepcopy(result['conversation_resolution']['validation_errors'])
    return {
        'analysis_goal': 'multi_label_failure_detection',
        'detection_status': ('supported_findings_with_unresolved_checks' if _has_unresolved_checks(result, errors) else 'supported_findings')
                            if labels else 'unresolved',
        'target_identity': copy.deepcopy(result.get('target_identity')),
        'conversation_resolution': copy.deepcopy(result.get('conversation_resolution')),
        'history_input_policy': result.get('history_input_policy'),
        'rewritten_question': result.get('rewritten_question'),
        'rewritten_question_source': result.get('rewritten_question_source'),
        'failures': labels,
        'semantic_failures': copy.deepcopy(result.get('supported_failures', [])),
        'pipeline_threshold_failures': copy.deepcopy(result.get('pipeline_failures', [])),
        'failures_by_stage': {stage: [code for code in labels if CODE_TO_STAGE[code] == stage]
                              for stage in dict.fromkeys(CODE_TO_STAGE.values())},
        'label_assessments': copy.deepcopy(result.get('label_assessments', {})),
        'evidence_and_reasons': copy.deepcopy(result.get('failure_explanations', {})),
        'pipeline_diagnostics': copy.deepcopy(result.get('pipeline_diagnostics', {})),
        'pipeline_explanations': copy.deepcopy(result.get('pipeline_explanations', {})),
        'held_checks': copy.deepcopy(result.get('multiturn_held_checks', {})),
        'assessment_availability': copy.deepcopy(result.get('assessment_availability', {})),
        'excluded_clarifications': copy.deepcopy(result.get('excluded_clarifications', [])),
        'excluded_clarification_findings': copy.deepcopy(result.get('excluded_clarification_findings', [])),
        'generation_skipped_reason': result.get('generation_skipped_reason'),
        'policy_diagnostics': copy.deepcopy(result.get('policy_diagnostics', {})),
        'unresolved_generation_claim_ids': copy.deepcopy(result.get('unresolved_generation_claim_ids', [])),
        'generation_uncertain_claim_ids': copy.deepcopy(result.get('generation_uncertain_claim_ids', [])),
        'generation_unresolved_claim_reasons': copy.deepcopy(result.get('generation_unresolved_claim_reasons', {})),
        'stage_validation_errors': errors,
        'rejected_failures': copy.deepcopy(result.get('rejected_failures', [])),
        'unresolved_failures': copy.deepcopy(result.get('unresolved_failures', [])),
        'semantic_correctness_verified': False,
    }
