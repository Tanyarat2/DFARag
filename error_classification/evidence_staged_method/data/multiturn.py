"""Adapt prepared MTRAG target records without selecting or executing turns."""
import copy
import json
from pathlib import Path

HISTORY_POLICIES = ('recorded-exposure',)


def _rewritten_question(row):
    """Read only recorded question-hint fields; never use judge or gold text."""
    trace = row.get('generation_trace')
    turn = trace.get('turn') if isinstance(trace, dict) else None
    value = turn.get('rewritten_query') if isinstance(turn, dict) else None
    if isinstance(value, str) and value.strip():
        return value, 'generation_trace.turn.rewritten_query'
    for field in ('rewritten_question', 'rewritten_query'):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value, field
    return None, None

def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} must be a nonempty string')
    return value


def _identity(item):
    """Use explicit document membership, otherwise the recorded document ID.

    A passage/summary ID is an atomic recorded identity. Never guess its parent
    by parsing offsets, comparing text, expanding source_passage_ids or rank.
    """
    ident = item.get('id', item.get('chunk_id'))
    if not isinstance(ident, (str, int)) or isinstance(ident, bool) or not str(ident).strip():
        raise ValueError('Every passage needs an explicit id or chunk_id')
    metadata = item.get('metadata') or {}
    if not isinstance(metadata, dict):
        raise ValueError('Passage metadata must be an object')
    parents = {str(obj[key]) for obj in (item, metadata) for key in ('doc_id', 'document_id')
               if obj.get(key) is not None and str(obj[key]).strip()}
    if len(parents) > 1:
        raise ValueError(f'Conflicting explicit document identities for {ident}')
    return str(ident), next(iter(parents), str(ident))


def _explicit_document(item):
    return any(obj.get(key) is not None and str(obj[key]).strip()
               for obj in (item, item.get('metadata') or {}) for key in ('doc_id', 'document_id'))


def _passages(items, field):
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError(f'{field} must be a list or null')
    result, seen = [], {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f'{field} entries must be objects')
        ident, document = _identity(item)
        text = _text(item.get('text'), f'{field}.text')
        identity = (document, text)
        if ident in seen and seen[ident] != identity:
            raise ValueError(f'Conflicting text or document membership for passage {ident}')
        seen[ident] = identity
        result.append(dict(copy.deepcopy(item), chunk_id=ident, doc_id=document))
    return result


def _history(row, target):
    original = row.get('history')
    if original is None:
        return [], 'missing'
    if not isinstance(original, list):
        raise ValueError('history must be a list or null')
    if len(original) > 2 * (target - 1):
        raise ValueError('history includes the target or future messages')
    for index, message in enumerate(original):
        if (not isinstance(message, dict) or message.get('role') != ('user' if index % 2 == 0 else 'assistant')
                or not isinstance(message.get('content'), str)):
            raise ValueError('history must contain ordered user/assistant role/content messages')
    status = 'complete' if len(original) == 2 * (target - 1) else 'partial'
    conversation = row.get('conversation')
    if conversation is not None:
        if (not isinstance(conversation, list) or len(conversation) != len(original) + 2
                or conversation[:-2] != original
                or conversation[-2] != {'role': 'user', 'content': row['question']}
                or conversation[-1] != {'role': 'assistant', 'content': row['answer']}):
            raise ValueError('conversation must be history plus only the designated question/answer')
    return copy.deepcopy(original), status


def build_mtrag_case_input(row, *, history_policy='recorded-exposure'):
    """Project one designated target; all three execution fields are same-run.

    Judge data, annotation decisions, null legacy placeholders and unrelated
    experiment records are deliberately not part of the classification packet.
    Full dialogue is context; generator history requires original exposure proof.
    """
    if not isinstance(row, dict):
        raise ValueError('MTRAG record must be an object')
    if history_policy not in HISTORY_POLICIES:
        raise ValueError('Unknown MTRAG history policy')
    target = row.get('turn')
    if type(target) is not int or target < 1:
        raise ValueError('turn must be a one-based positive integer')
    case_id = _text(row.get('case_id'), 'case_id')
    question = _text(row.get('question'), 'question')
    answer = _text(row.get('answer'), 'answer')
    gold = row.get('gold')
    if gold is not None and not isinstance(gold, str):
        raise ValueError('gold must be a string or null')
    history, history_status = _history(row, target)
    rewritten_question, rewritten_source = _rewritten_question(row)
    retrieved = _passages(row.get('retrieved_documents'), 'retrieved_documents')
    selected = _passages(row.get('selected_passages'), 'selected_passages')
    if row.get('contexts') is not None and selected is not None:
        if row['contexts'] != [p['text'] for p in selected]:
            raise ValueError('contexts differs from the ordered selected_passages text')
    by_id = {p['chunk_id']: p for p in retrieved or []}
    membership = []
    for rank, passage in enumerate(selected or [], 1):
        source = by_id.get(passage['chunk_id'])
        if source is not None and not _explicit_document(row['selected_passages'][rank - 1]):
            passage['doc_id'] = source['doc_id']
        if source is not None and (source['text'] != passage['text'] or source['doc_id'] != passage['doc_id']):
            raise ValueError(f'Selected passage {passage["chunk_id"]} conflicts with its retrieved record')
        if source is None and retrieved is not None and len(retrieved) == 20:
            raise ValueError(f'Selected passage {passage["chunk_id"]} is absent from the complete retrieved set')
        membership.append({'selected_rank': rank, 'chunk_id': passage['chunk_id'],
                           'doc_id': passage['doc_id'], 'retrieved_id_match': source is not None,
                           'retrieval_rank': source.get('retrieval_rank') if source else None})
    gold_items = _passages(row.get('gold_documents'), 'gold_documents')
    references = None if gold_items is None else [dict(p, id=p['chunk_id']) for p in gold_items]
    for original, reference in zip(row.get('gold_documents') or [], references or []):
        source = by_id.get(reference['chunk_id'])
        if source is not None and not _explicit_document(original):
            reference['doc_id'] = source['doc_id']
    # Retrieved records are observed indexed units, not a complete index. Optional
    # explicit index evidence can establish availability of a missed requirement.
    indexed = _passages(row.get('indexed_reference_chunks'), 'indexed_reference_chunks')
    indexed_by_id = {p['chunk_id']: p for p in retrieved or []}
    for passage in indexed or []:
        previous = indexed_by_id.get(passage['chunk_id'])
        if previous and (previous['text'], previous['doc_id']) != (passage['text'], passage['doc_id']):
            raise ValueError('Explicit indexed evidence conflicts with a retrieved record')
        indexed_by_id[passage['chunk_id']] = passage
    indexed = list(indexed_by_id.values()) if retrieved is not None or indexed is not None else None
    def stage_status(items, expected):
        return 'missing' if items is None else ('complete' if len(items) == expected else 'partial')
    case = {
        'case_id': case_id, 'turn_id': str(row.get('dataset_turn', target)),
        'original_question': question, 'original_rag_answer': answer, 'gold_answer': gold,
        'conversation_history': history, 'generation_history': [],
        'retrieved_candidates': retrieved, 'generation_context': selected,
        'source_documents': references, 'indexed_chunks': indexed,
        'trace_status': {
            'retrieved_candidates': stage_status(retrieved, 20),
            'generation_context': stage_status(selected, 5),
            'generation_history': history_status,
            'indexed_chunks': 'partial observed indexed units; not the complete index',
            'source_documents': 'reference passages only; not full parent documents'},
        'pipeline_metadata': {
            'dataset': 'MTRAG', 'method': row.get('method'), 'run': row.get('run'),
            'corpus_domain': row.get('domain'),
            'conversation_id': row.get('id'), 'target_turn': target,
            'dataset_turn': row.get('dataset_turn'), 'task_id': row.get('task_id'),
            'history_status': history_status, 'execution_evidence': 'same_original_mtrag_execution',
            'history_input_policy': history_policy,
            'evaluated_answer_field': 'answer',
            'recorded_answerability': copy.deepcopy(row.get('answerability')),
            'document_identity_policy': 'explicit_doc_id_or_exact_recorded_id; no inferred parents',
            'selection_membership': membership,
            'history_support_policy': 'verified_exposure; independent_claim_grounding',
            'source_documents_scope': 'reference_passages_only'},
    }
    if rewritten_question is not None:
        case['rewritten_question'] = rewritten_question
        case['pipeline_metadata']['rewritten_question_source'] = rewritten_source
    from ..evidence.history_evidence import POLICY, project_history
    case['historical_evidence'] = _passages(row.get('historical_evidence'), 'historical_evidence')
    supplied, audit, exposure_status = project_history(row, case, history_status)
    case['generation_history'], case['history_evidence'] = supplied, audit
    case['trace_status']['generation_history'] = exposure_status
    case['pipeline_metadata']['history_evidence_policy'] = POLICY
    from ..evidence.conversation_packet import build_packet, reference_history
    case['conversation_context'] = build_packet(case,
        reference_history(row, history, target), row.get('retrieval_history_evidence'),
        row.get('history_answer_origins'))
    if 'reference_history_recovery' in row:
        case['reference_history_recovery'] = copy.deepcopy(row['reference_history_recovery'])
    return case


def load_mtrag_cases(path, *, limit=None, case_ids=None, history_evidence=None, history_policy='recorded-exposure',
                     reference_tasks=None, answerability_tasks=None):
    """Read selected records only; never compute first failure or deduplicate turns."""
    path = Path(path)
    if history_policy not in HISTORY_POLICIES:
        raise ValueError('Unknown MTRAG history policy')
    if path.is_dir():
        paths = [path / name for name in ('Vector.json', 'HippoRag.json', 'Raptor.json', 'SelfRAG.json')]
    else:
        paths = [path]
    rows = []
    for source in paths:
        records = json.loads(source.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError(f'{source} must contain a JSON list')
        if any(not isinstance(record, dict) for record in records):
            raise ValueError(f'{source} records must be objects')
        rows.extend(records)
    if case_ids is not None:
        requested = set(case_ids)
        rows = [r for r in rows if r.get('case_id') in requested]
        if requested - {r.get('case_id') for r in rows}:
            raise ValueError('Requested case IDs not found')
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError('limit must be a positive integer or null')
        rows = rows[:limit]
    if history_evidence is not None:
        entries = history_evidence.get('cases', {})
        if not isinstance(entries, dict) or any(not isinstance(entry, dict) or set(entry) - {
                'generator_history_evidence', 'history_grounding', 'historical_evidence',
                'reference_history', 'retrieval_history_evidence', 'history_answer_origins'} for entry in entries.values()):
            raise ValueError('History sidecar may contain only exposure and grounding evidence, never execution replacements')
        rows = [dict(row, **copy.deepcopy(entries.get(row['case_id'], {}))) for row in rows]
    if reference_tasks is not None:
        from .reference_history import recover_reference_history
        rows = recover_reference_history(rows, reference_tasks)
    cases = [build_mtrag_case_input(row, history_policy=history_policy) for row in rows]
    if answerability_tasks is not None:
        from ..answerability.metadata import attach_metadata
        cases = attach_metadata(cases, answerability_tasks)
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case_id; method/run/target identities must be unique')
    return cases


def validate_mtrag_case(case):
    """Recheck boundary and trust projection before any resolution/model request."""
    metadata = case.get('pipeline_metadata') or {}
    target = metadata.get('target_turn')
    if metadata.get('dataset') != 'MTRAG' or type(target) is not int or target < 1:
        raise ValueError('multiturn=True requires a case prepared by build_mtrag_case_input')
    supplied = case.get('conversation_history')
    if metadata.get('history_status') == 'missing':
        if supplied:
            raise ValueError('Missing history status conflicts with observed messages')
        supplied = None
    history, status = _history({'history': supplied,
                                'question': case['original_question'], 'answer': case['original_rag_answer']}, target)
    if status != metadata.get('history_status'):
        raise ValueError('History boundary/completeness differs from the prepared case')
    from ..evidence.history_evidence import POLICY, project_history
    if metadata.get('history_evidence_policy') != POLICY:
        raise ValueError('Reprepare MTRAG input with current history exposure policy')
    if metadata.get('history_input_policy', 'recorded-exposure') not in HISTORY_POLICIES:
        raise ValueError('Unknown MTRAG history policy')
    audit = case.get('history_evidence') or {}
    row = {'case_id': case['case_id'], 'task_id': metadata.get('task_id'), 'turn': target,
        'question': case['original_question'], 'answer': case['original_rag_answer'],
        'history': supplied, 'selected_passages': case.get('generation_context'),
        'retrieved_documents': case.get('retrieved_candidates'),
        'generator_history_evidence': audit.get('proof'),
        'history_grounding': audit.get('grounding_annotations', [])}
    expected, expected_audit, exposure_status = project_history(row, case, status)
    if case.get('generation_history') != expected:
        if metadata.get('history_input_policy', 'recorded-exposure') == 'recorded-exposure':
            raise ValueError('Only recorded user/assistant messages with verified exposure may enter generation_history')
        raise ValueError('Generation history must match the selected recorded-exposure or full-conversation policy')
    if audit != expected_audit or case['trace_status']['generation_history'] != exposure_status:
        raise ValueError('History exposure/grounding audit differs from verified projection')
    from ..evidence.conversation_packet import validate_packet
    validate_packet(case)
