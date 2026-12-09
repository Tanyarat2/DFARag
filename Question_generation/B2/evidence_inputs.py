"""Reference-assisted diagnostic inputs with original evidence kept in separate scopes."""
import json
from pathlib import Path

from .inputs import load_cases
from .stage_evidence import EXPERIMENT_SCOPES, attach_stages, upstream_scopes


def passages(items, field):
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError(f'{field} must be a list or null')
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or not isinstance(item.get('text'), str):
            raise ValueError(f'{field}[{i}] needs recorded text')
        doc = {'chunk_id': str(item.get('chunk_id') or item.get('id') or f'{field}_{i}'),
               'text': item['text']}
        for key in ('title', 'doc_id'):
            if isinstance(item.get(key), str):
                doc[key] = item[key]
        result.append(doc)
    if len({d['chunk_id'] for d in result}) != len(result):
        raise ValueError(f'{field} contains duplicate passage IDs')
    return result


def prepare_case(row, base, include_saved_experiment=False):
    """Whitelist content; optional later experiments retain a separate execution scope."""
    selected = base.get('generation_context')
    # Preserve explicit document membership without guessing it from chunk IDs.
    raw_selected = row.get('selected_passages')
    if selected is not None and isinstance(raw_selected, list) and len(raw_selected) == len(selected):
        selected = [dict(p, **({'doc_id': raw['doc_id']} if isinstance(raw, dict)
                              and isinstance(raw.get('doc_id'), str)
                              and raw.get('chunk_id', raw.get('id')) == p['chunk_id']
                              and raw.get('text') == p['text'] else {}))
                    for p, raw in zip(selected, raw_selected)]
    trace = row.get('generation_trace') or {}
    turn = trace.get('turn') or {}
    matched = (trace.get('status') == 'exact_match'
               and turn.get('question') == base['question']
               and turn.get('answer') == base['original_rag_answer']
               and isinstance(turn.get('passages'), list)
               and selected is not None
               and [p.get('text') for p in turn['passages']] == [p['text'] for p in selected])
    history = turn.get('history')
    history_text = ([m if isinstance(m, str) else m.get('content') if isinstance(m, dict) else None
                     for m in history] if isinstance(history, list) else None)
    generation_history = ([{'chunk_id': f'generation_history_{i}', 'text': value}
                           for i, value in enumerate(history_text, 1)]
                          if matched and history_text is not None and all(isinstance(v, str) for v in history_text) else None)
    explicit_status = row.get('trace_status') or {}
    retrieved = passages(row.get('original_retrieved_candidates'), 'original_retrieved_candidates')
    reference = passages(row.get('gold_documents'), 'gold_documents')
    if (row.get('gold_support') or {}).get('status') not in (None, 'available'):
        reference = None
    gold = row.get('gold')
    if gold is not None and not isinstance(gold, str):
        raise ValueError('gold must be reference text or null')
    # Presence of a list is not proof that it is the complete original candidate pool.
    retrieval_status = 'missing: original candidate pool not recorded'
    if retrieved is not None:
        retrieval_status = explicit_status.get('retrieved_candidates') or 'unknown completeness: explicit original candidates'
        if not isinstance(retrieval_status, str):
            raise ValueError('trace_status.retrieved_candidates must be text')
    selection_status = ('missing' if selected is None else 'complete: exact original generator trace match'
                        if matched else 'unknown historical identity/completeness: saved selected passages')
    case = {**base, 'generation_context': selected, 'generation_history': generation_history,
            'conversation_id': str(row['id']), 'original_turn': row['turn'],
            'conversation_number': row.get('conversation_number'), 'source_method': row['method'],
            'reference_answer': gold, 'reference_documents': reference,
            'original_retrieved_candidates': retrieved,
            'trace_status': {'retrieved_candidates': retrieval_status, 'generation_context': selection_status},
            'seed_assessment': {'source': 'previously selected failed turn; existing MTRAG judgment is not rerun',
                                'failure_cause': 'not supplied'},
            'evidence_policy': {
                'reference_access': 'evaluator only; excluded from question generation, review and diagnostic answers',
                'later_retrieval_experiments': 'excluded from historical attribution',
                'original_retrieval_available': retrieved is not None,
                'selected_context_exact_trace_match': matched,
                'history_text_matches_original_input': history_text == [m['content'] for m in base['conversation_history']],
                'history': 'recorded conversation; assistant messages are not independently verified facts',
                'new_answers': 'record analyst outputs, not new executions of the original RAG backend'}}
    return attach_stages(case, row) if include_saved_experiment else case


def load_evidence_cases(path, count=3, requested_ids=None, include_saved_experiment=False):
    if count < 1:
        raise ValueError('conversations must be positive')
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty Failure_data JSON array')
    if any(not isinstance(r, dict) or not r.get('id') or not r.get('method') or 'turn' not in r for r in rows):
        raise ValueError('Each record needs id, method and turn')
    available = list(dict.fromkeys(str(r['id']) for r in rows))
    ids = list(dict.fromkeys(requested_ids)) if requested_ids else available[:count]
    if (requested_ids is None and len(ids) < count) or any(cid not in available for cid in ids):
        raise ValueError('Requested conversation IDs/count are not available')
    bases = load_cases(path, len(rows))
    return [prepare_case(row, base, include_saved_experiment) for row, base in zip(rows, bases) if str(row['id']) in ids]


def evidence_scopes(case):
    """Separate truth evidence, original observations and evaluator references."""
    scopes = {
        'selected_context': case.get('generation_context'),
        'retrieved_candidates': case.get('original_retrieved_candidates'),
        'original_answer': [{'chunk_id': 'original_answer', 'text': case['original_rag_answer']}],
        'history': [{'chunk_id': f'history_{i}', 'text': m['content'], 'role': m['role']}
                    for i, m in enumerate(case['conversation_history'], 1)],
        'reference_documents': case.get('reference_documents'),
        'reference_answer': None if case.get('reference_answer') is None else [
            {'chunk_id': 'reference_answer', 'text': case['reference_answer']}],
    }
    def tagged(source, records):
        return [{'chunk_id': f'{source}:{p["chunk_id"]}', 'text': p['text'],
                 'source': source, 'original_chunk_id': p['chunk_id']} for p in records]
    question = [{'chunk_id': 'current_question', 'text': case['question']}]
    question_answer = (tagged('original_question', question)
                       + tagged('original_answer', scopes['original_answer']))
    # Compare the answer with actual input in one probe. Original answer text is
    # an observation to check, never factual support for its own claims.
    scopes['answer_support'] = (None if scopes['selected_context'] is None else
                                question_answer + tagged('selected_context', scopes['selected_context']))
    scopes['turn_alignment'] = question_answer + tagged('history', scopes['history'])
    if 'stage_audit' in case:
        scopes.update(upstream_scopes(case))
    return scopes


def classifier_input(case, turns):
    """Use the existing E1–E16 classifier with original evidence and probe observations."""
    docs = case.get('reference_documents')
    # Later reranking observations cannot establish the cause of an earlier answer.
    # Preserve transcript probe numbers even after excluding a later-experiment
    # or unsupported answer. Viewer citation links must point to the same probe.
    turns = [(i, t) for i, t in enumerate(turns, 1)
             if t.get('evidence_scope') not in EXPERIMENT_SCOPES
             and (t.get('evidence_verification') or {}).get('status') == 'supported']
    return {
        'case_id': case['query_id'], 'original_question': case['question'],
        'original_rag_answer': case['original_rag_answer'],
        'gold_answer': case.get('reference_answer'),
        'source_documents': None if docs is None else [
            {'doc_id': p.get('doc_id', p['chunk_id']), 'text': p['text']} for p in docs],
        'indexed_chunks': None,
        'retrieved_candidates': case.get('original_retrieved_candidates'),
        'generation_context': case.get('generation_context'),
        'conversation_history': case['conversation_history'],
        'generation_history': case.get('generation_history'),
        'trace_status': dict(case['trace_status'], source_documents='reference passages only; not a full corpus',
                             indexed_chunks='missing'),
        'subquestions': [t['question'] for _, t in turns],
        'probe_observations': [
            {'probe_id': f'probe_{i}', 'question': t['question'], 'answer': t['response'],
             'scope': t['evidence_scope'], 'verification': t.get('evidence_verification'),
             'check_type': t.get('check_type'), 'anchor': t.get('anchor'),
             'diagnostic_finding': (t.get('evidence_verification') or {}).get('finding'),
             'citations': t['rag_trace']['answer_evidence'],
             'note': 'Later diagnostic analysis of frozen records; not historical generator input.'}
            for i, t in turns],
        'pipeline_metadata': {
            'trace_provenance': case['evidence_policy'],
            'note': 'Reference-assisted frozen-record diagnosis. Gold is evaluator-only. '
                    'Probe answers do not establish what the original RAG internally did. '
                    'Original outside-knowledge permission is unverified. '
                    'Assistant history is an observation, not independently verified truth. '
                    'Only supported original-record diagnostic findings are included. '
                    'For alignment compare the current requested relation with the relation actually answered; '
                    'acknowledgement alone does not establish resolution, and a relevant partial answer '
                    'does not automatically substitute a different information need. '
                    'Apply the existing taxonomy without copying a diagnostic conclusion into a failure label.'},
    }
