"""Stage-specific evidence packs and coverage of the shared annotation rubric.

Only taxonomy definitions are imported. Per-turn human decisions are never read.
"""
from copy import deepcopy
from annotate_server.failure_taxonomy import DEFINITIONS, TAXONOMY_VERSION

from .evidence_inputs import passages
from .observed_evidence import observed_case

CODES = tuple(f'E{i}' for i in range(1, 17))
RUBRIC = {code: {key: DEFINITIONS[code][key] for key in ('name', 'stage', 'check', 'need', 'missing')}
          for code in CODES}
CHECK_TYPES = {**{c: 'evidence_availability' for c in CODES},
               'E4': 'retrieval_coverage', 'E5': 'retrieval_relevance', 'E6': 'retrieval_relevance',
               'E7': 'selection_retention', 'E8': 'selection_precision', 'E10': 'claim_support',
               'E12': 'requested_omission', 'E13': 'evidence_interpretation', 'E14': 'turn_alignment',
               'E15': 'timeline', 'E16': 'numerical'}


def prepare_coverage(case, row):
    case = deepcopy(case)
    if 'stage_audit' not in case:
        from .stage_evidence import attach_stages
        # Inspect explicit original reranker logs without opting into later data.
        case = attach_stages(case, {k: v for k, v in row.items()
                                    if k not in {'retrieval_experiment', 'reranking_experiment'}})
    case['coverage_protocol'] = 'all_types_v1'
    case['coverage_rubric'] = TAXONOMY_VERSION
    case['reference_answerability'] = row.get('answerability') if row.get('answerability') in ('ANSWERABLE', 'UNANSWERABLE') else None
    case['indexed_chunks'] = passages(row.get('original_indexed_chunks'), 'original_indexed_chunks')
    case['original_source_documents'] = passages(row.get('original_source_documents'), 'original_source_documents')
    return case


def tagged(source, records):
    return [{'chunk_id': f'{source}:{p["chunk_id"]}', 'text': p['text'], 'source': source,
             'original_chunk_id': p['chunk_id'], **{k: p[k] for k in ('rank', 'doc_id', 'title', 'role') if k in p}}
            for p in records or []]


def evidence_pack(case, code, *, include_references=True):
    if not include_references:
        case = observed_case(case)
    stage = RUBRIC[code]['stage']
    question = tagged('original_question', [{'chunk_id': 'current_question', 'text': case['question']}])
    history = tagged('history', [{'chunk_id': f'message_{i}', 'text': m['content'], 'role': m['role']}
                                 for i, m in enumerate(case['conversation_history'], 1)])
    gold_docs = tagged('reference_documents', case.get('reference_documents'))
    gold_answer = tagged('reference_answer', [] if case.get('reference_answer') is None else [
        {'chunk_id': 'reference_answer', 'text': case['reference_answer']}])
    candidates = case.get('original_retrieved_candidates')
    selected = case.get('generation_context')
    execution, limitations = 'original_saved_records', []
    pool_complete = str(case.get('trace_status', {}).get('retrieved_candidates', '')).lower().startswith('complete')
    if stage in {'Retrieval', 'Reranking'}:
        original_pair = (case.get('stage_audit') or {}).get('original', {}).get('selection') == 'available'
        experiment = case.get('saved_experiment') or {}
        if (candidates is None or stage == 'Reranking' and not original_pair) and experiment.get('available'):
            candidates, selected = experiment['retrieved'], experiment['selected']
            execution = experiment['execution_id']
            limitations = list(experiment['limitations'])
            pool_complete = experiment['retrieval_complete']
    required = {'original_question'}
    missing = []
    records = question + history
    if stage == 'Chunking':
        if case.get('indexed_chunks') is None:
            missing.append('Original indexed chunks and their boundaries are not recorded.')
        if case.get('original_source_documents') is None:
            missing.append('Original source text/adjacent boundaries are not recorded.')
        records += tagged('indexed_chunks', case.get('indexed_chunks')) + tagged('source_documents', case.get('original_source_documents')) + gold_docs
        required.update(p['source'] for p in records if p['source'] in {'indexed_chunks', 'source_documents', 'reference_documents'})
    elif stage in {'Retrieval', 'Reranking'}:
        if candidates is None:
            missing.append('The selected upstream execution has no retrieved candidate pool.')
        if include_references and case.get('reference_documents') is None:
            missing.append('Reference documents are not recorded.')
        records += tagged('retrieved_candidates', candidates) + gold_docs
        if code == 'E4' and execution == 'original_saved_records' and case.get('indexed_chunks'):
            records += tagged('indexed_chunks', case['indexed_chunks'])
            required.add('indexed_chunks')
        if candidates:
            required.add('retrieved_candidates')
        if gold_docs:
            required.add('reference_documents')
        if stage == 'Reranking':
            if selected is None or execution == 'original_saved_records' and not original_pair:
                missing.append('Matching before/after reranking records are unavailable.')
            records += tagged('selected_context', selected)
            if selected:
                required.add('selected_context')
    else:
        if selected is None:
            missing.append('Original selected context is not recorded.')
        if include_references and case.get('reference_answer') is None:
            missing.append('Reference answer is not recorded.')
        records += tagged('selected_context', selected) + tagged('original_answer', [
            {'chunk_id': 'original_answer', 'text': case['original_rag_answer']}]) + gold_answer
        required.add('original_answer')
        if selected:
            required.add('selected_context')
        if gold_answer:
            required.add('reference_answer')
        if code == 'E11':
            missing.append('The saved records do not establish whether a claim came from model knowledge.')
    pack = {'code': code, 'stage': stage, 'rubric': RUBRIC[code], 'rubric_version': TAXONOMY_VERSION,
            'scope': 'type_' + stage.lower(), 'execution': execution, 'scoped_records': records,
            'required_evidence_sources': sorted(required), 'missing_evidence': missing,
            'limitations': limitations,
            'reference_answerability': case.get('reference_answerability'),
            'original_index_available': execution == 'original_saved_records' and bool(case.get('indexed_chunks')),
            'candidate_pool_complete': pool_complete,
            'trace_status': case.get('trace_status'),
            'roles': {'reference_answer': 'Evaluator reference only, not original generator input.',
                      'reference_documents': 'Evaluator reference only; ID absence is not semantic absence.',
                      'original_answer': 'Unverified response being diagnosed, not evidence of its own truth.',
                      'history': 'Interpret the request; assistant claims are not independently verified.',
                      'execution': 'Never combine a later retrieved pool with original selected context.'}}
    if not include_references:
        pack.pop('reference_answerability')
        for source in ('reference_answer', 'reference_documents'):
            pack['roles'].pop(source)
    return pack


def initial_coverage(case):
    result = {}
    for code in CODES:
        # Reference availability must not determine which questions get asked.
        pack = evidence_pack(case, code, include_references=False)
        missing = pack['missing_evidence']
        result[code] = {'code': code, 'name': RUBRIC[code]['name'], 'stage': RUBRIC[code]['stage'],
                        'result': 'unknown' if missing else 'pending',
                        'reason': ' '.join(missing) if missing else 'Awaiting a diagnostic question and evidence review.',
                        'execution': pack['execution'], 'provisional': pack['execution'] != 'original_saved_records',
                        'probe_id': None, 'evidence': []}
    return result
