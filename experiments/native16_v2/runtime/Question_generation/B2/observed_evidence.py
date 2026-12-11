"""Allowlisted evidence for the gold-blind diagnostic interview.

Evaluator packs and verdicts must never be fed back into question planning.
References may independently overlap with observed passages; those passages
remain legitimate inputs, without any indication that they are gold.
"""
from copy import deepcopy

ACCESS_POLICY = 'gold_blind_interview_v1'


def observed_case(case):
    keys = ('query_id', 'question', 'original_rag_answer', 'conversation_id',
            'conversation_number', 'original_turn', 'source_method',
            'conversation_history', 'generation_history', 'generation_context',
            'original_retrieved_candidates', 'indexed_chunks', 'original_source_documents',
            'trace_status')
    result = {k: deepcopy(case[k]) for k in keys if k in case}
    def records(items):
        return None if items is None else [{k: deepcopy(p[k]) for k in (
            'chunk_id', 'text', 'doc_id', 'title', 'rank', 'role') if k in p} for p in items]
    for key in ('generation_context', 'generation_history', 'original_retrieved_candidates',
                'indexed_chunks', 'original_source_documents'):
        if key in result:
            result[key] = records(result[key])
    result['conversation_history'] = [{k: deepcopy(m[k]) for k in ('role', 'content') if k in m}
                                      for m in case.get('conversation_history', [])]
    policy = case.get('evidence_policy') or {}
    result['evidence_policy'] = {k: deepcopy(policy[k]) for k in (
        'original_retrieval_available', 'selected_context_exact_trace_match',
        'history_text_matches_original_input', 'history', 'new_answers',
        'later_retrieval_experiments') if k in policy}
    result['evidence_policy']['reference_access'] = 'Evaluator only; excluded from this interview.'
    experiment = case.get('saved_experiment')
    if experiment is not None:
        result['saved_experiment'] = {k: deepcopy(experiment[k]) for k in (
            'available', 'status', 'execution_id', 'original_execution',
            'lineage_verified', 'retrieval_complete', 'retrieved', 'selected',
            'limitations') if k in experiment}
        for key in ('retrieved', 'selected'):
            if key in result['saved_experiment']:
                result['saved_experiment'][key] = records(result['saved_experiment'][key])
    if 'stage_audit' in case:
        # Gold ID matches/recall/drop counts are evaluator-derived signals.
        original = case['stage_audit'].get('original') or {}
        result['stage_audit'] = {'original': {k: deepcopy(original[k]) for k in (
            'retrieval', 'selection', 'generation_context') if k in original}}
    return result


def blind_observations(turns):
    """Prior validated blind answers, selected independently of judge verdicts."""
    result = []
    for turn in turns:
        if turn.get('answer_validation_failure'):
            continue
        trace = turn.get('rag_trace') or {}
        result.append({k: deepcopy(turn[k]) for k in (
            'question', 'response', 'check_code', 'check_type', 'evidence_scope',
            'execution', 'stage', 'check_codes') if k in turn} | {
                'abstained': bool(trace.get('abstained')),
                'evidence': deepcopy(trace.get('answer_evidence', [])),
                'note': 'Unverified diagnostic observation; not an evaluator finding.'})
    return result
