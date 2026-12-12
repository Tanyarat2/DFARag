"""Evidence-only E1-E16 contracts. No benchmark references or human decisions."""
from copy import deepcopy
import json

from . import evidence_guided as b2
from .evidence_inputs import prepare_case, passages
from .inputs import context_fields, iter_case_rows
from .observed_evidence import observed_case
from .stage_evidence import attach_stages
from .type_checks import CODES, RUBRIC

ACCESS_POLICY = 'observed_records_only_v1'
STAGES = {stage: tuple(c for c in CODES if RUBRIC[c]['stage'] == stage)
          for stage in ('Chunking', 'Retrieval', 'Reranking', 'Generation')}

# Every positive label must establish all its necessary conditions independently.
RULES = {
    'E1': ('needed_meaning_fragmented', 'fragmentation_visible_at_original_boundaries'),
    'E2': ('multiple_unrelated_topics_in_original_chunk', 'material_dilution_or_distraction'),
    'E3': ('dependent_context_split', 'needed_entity_or_relation_link_broken'),
    'E4': ('needed_evidence_in_matching_index', 'missing_from_complete_candidates', 'no_equivalent_retrieved_support'),
    'E5': ('whole_pool_only_loosely_relevant', 'little_help_for_actual_requirements'),
    'E6': ('observable_word_or_entity_overlap', 'wrong_requested_meaning_or_relation',
           'distinct_from_other_requirements_counterevidence_or_partial_support'),
    'E7': ('essential_support_in_candidates', 'reranker_cutoff_dropped_support', 'no_equivalent_selected_support'),
    'E8': ('selected_passage_irrelevant_to_requirements', 'reranker_ranked_it_within_cutoff'),
    'E9': ('corpus_unanswerable_or_materially_ambiguous', 'unjustified_substantive_answer_without_limitation'),
    'E10': ('request_answerable_from_observed_evidence', 'material_invented_detail_established', 'no_observed_verified_support_for_detail'),
    'E11': ('observable_information_origin', 'outside_knowledge_used_instead_of_required_evidence'),
    'E12': ('essential_requested_detail', 'detail_available_in_selected_input', 'detail_omitted_from_answer'),
    'E13': ('specific_selected_meaning', 'answer_misstates_or_combines_that_meaning'),
    'E14': ('current_turn_intent_established_from_history', 'answer_facts_supported', 'answer_addresses_different_aspect'),
    'E15': ('material_temporal_claim', 'temporal_conflict_with_observed_evidence'),
    'E16': ('material_quantitative_claim', 'quantity_unit_or_calculation_conflict'),
}
SOURCES = {
    **{c: {'original_question', 'indexed_chunks', 'source_documents', 'chunk_boundaries'} for c in ('E1', 'E2', 'E3')},
    'E4': {'original_question', 'indexed_chunks', 'retrieved_candidates'},
    'E5': {'original_question', 'retrieved_candidates'}, 'E6': {'original_question', 'retrieved_candidates'},
    'E7': {'original_question', 'retrieved_candidates', 'selected_context', 'reranking_trace'},
    'E8': {'original_question', 'retrieved_candidates', 'selected_context', 'reranking_trace'},
    'E9': {'original_question', 'original_answer'},
    'E10': {'original_question', 'original_answer', 'selected_context'},
    'E11': {'original_answer', 'selected_context', 'information_origin'},
    'E12': {'original_question', 'original_answer', 'selected_context'},
    'E13': {'original_answer', 'selected_context'},
    'E14': {'original_question', 'original_answer', 'selected_context'},
    'E15': {'original_answer', 'selected_context'}, 'E16': {'original_answer', 'selected_context'},
}
PROOF_ROLES = {
    'needed_meaning_fragmented': ('original_question', 'indexed_chunks', 'source_documents'),
    'fragmentation_visible_at_original_boundaries': ('indexed_chunks', 'source_documents', 'chunk_boundaries'),
    'multiple_unrelated_topics_in_original_chunk': ('original_question', 'indexed_chunks'),
    'material_dilution_or_distraction': ('original_question', 'indexed_chunks'),
    'dependent_context_split': ('indexed_chunks', 'source_documents', 'chunk_boundaries'),
    'needed_entity_or_relation_link_broken': ('original_question', 'indexed_chunks', 'source_documents'),
    'needed_evidence_in_matching_index': ('original_question', 'indexed_chunks'),
    'missing_from_complete_candidates': ('indexed_chunks', 'retrieved_candidates'),
    'no_equivalent_retrieved_support': ('original_question', 'retrieved_candidates'),
    'whole_pool_only_loosely_relevant': ('original_question', 'retrieved_candidates'),
    'little_help_for_actual_requirements': ('original_question', 'retrieved_candidates'),
    'observable_word_or_entity_overlap': ('original_question', 'retrieved_candidates'),
    'wrong_requested_meaning_or_relation': ('original_question', 'retrieved_candidates'),
    'distinct_from_other_requirements_counterevidence_or_partial_support': ('original_question', 'retrieved_candidates'),
    'essential_support_in_candidates': ('original_question', 'retrieved_candidates'),
    # Relevance/essentiality is established by the candidate condition; the
    # cutoff condition is established by the recorded reranker membership.
    # Repeating that candidate quote here adds no new evidence.
    'reranker_cutoff_dropped_support': ('reranking_trace',),
    'no_equivalent_selected_support': ('original_question', 'selected_context'),
    'selected_passage_irrelevant_to_requirements': ('original_question', 'selected_context'),
    'reranker_ranked_it_within_cutoff': ('reranking_trace',),
    'corpus_unanswerable_or_materially_ambiguous': ('original_question',),
    'unjustified_substantive_answer_without_limitation': ('original_question', 'original_answer'),
    'request_answerable_from_observed_evidence': ('original_question', 'selected_context|source_documents|indexed_chunks'),
    'material_invented_detail_established': ('original_answer', 'selected_context|source_documents|indexed_chunks'),
    'no_observed_verified_support_for_detail': ('original_answer', 'selected_context'),
    'observable_information_origin': ('information_origin',),
    'outside_knowledge_used_instead_of_required_evidence': ('original_answer', 'selected_context', 'information_origin'),
    'essential_requested_detail': ('original_question',),
    'detail_available_in_selected_input': ('original_question', 'selected_context'),
    'detail_omitted_from_answer': ('original_question', 'selected_context', 'original_answer'),
    'specific_selected_meaning': ('selected_context',),
    'answer_misstates_or_combines_that_meaning': ('original_answer', 'selected_context'),
    'current_turn_intent_established_from_history': ('original_question',),
    'answer_facts_supported': ('original_answer', 'selected_context'),
    'answer_addresses_different_aspect': ('original_question', 'original_answer'),
    'material_temporal_claim': ('original_answer',),
    'temporal_conflict_with_observed_evidence': ('original_answer', 'selected_context'),
    'material_quantitative_claim': ('original_answer',),
    'quantity_unit_or_calculation_conflict': ('original_answer', 'selected_context'),
}
NEGATIVE_PROOF_ROLES = {
    # Showing that the answer includes a requested detail does not also require
    # proving that the detail was available in the selected input.
    'detail_omitted_from_answer': ('original_question', 'original_answer'),
    'material_invented_detail_established': ('original_answer', 'selected_context|source_documents|indexed_chunks'),
}
PROBE_TARGETS = {
    'chunk_fragmentation': ('E1', 'Compare missing required meaning with original source and chunk boundaries.'),
    'chunk_dilution': ('E2', 'Inspect mixed topics and material dilution in the original indexed chunk.'),
    'broken_context_link': ('E3', 'Trace a dependent entity/relation across matching original boundaries.'),
    'indexed_coverage': ('E4', 'Find required indexed evidence missing from the complete retrieved pool.'),
    'pool_relevance': ('E5', 'Assess the entire candidate pool against each actual requirement.'),
    'retrieved_meaning': ('E6', 'Compare word/entity matches with the requested actor, relation, time or meaning.'),
    'meaning_countercheck': ('E6', 'Test whether suspected drift instead supports another requirement, supplies relevant counterevidence, is partial support, or depends on an invented scope constraint.'),
    'selection_retention': ('E7', 'Trace essential retrieved facts through actual reranker cutoff and equivalent selected support.'),
    'selection_relevance': ('E8', 'Inspect relevance of selected passages and their actual reranker ranks.'),
    'abstention_basis': ('E9', 'Inspect material ambiguity or established corpus unanswerability, and how the answer handles that limitation.'),
    'claim_grounding': ('E10', 'Trace exact material original claims to selected evidence; distinguish support gaps from established invention.'),
    'knowledge_origin': ('E11', 'Inspect recorded information-origin evidence, not merely an unsupported claim.'),
    'required_omission': ('E12', 'Compare an essential requested detail available in selected input with what the original answer includes.'),
    'evidence_interpretation': ('E13', 'Compare a specific selected meaning with the corresponding original claim.'),
    'turn_alignment': ('E14', 'Compare the current conversational action and requested aspect with the answer response action and focus.'),
    'timeline': ('E15', 'Compare an actual original temporal assertion with recorded dates/order.'),
    'quantities': ('E16', 'Compare an actual original quantity/unit/calculation with recorded source values.'),
}

PASSAGE_KEYS = ('id', 'chunk_id', 'text', 'doc_id', 'title', 'rank', 'retrieval_rank', 'rerank_rank', 'start', 'end')
ROW_KEYS = ('case_id', 'id', 'method', 'turn', 'dataset_turn', 'conversation_number', 'question',
            'original_question', 'original_rag_answer', 'rag_answer_final', 'answer')


def reject_privileged_fields(value):
    """Protect direct Python callers as well as the allowlisted CLI loader."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.startswith('gold') or key in {'reference_answer', 'reference_documents', 'reference_answerability',
                'answerability', 'annotations', 'human_labels', 'failure_types', 'judge_evaluation'}:
                raise ValueError('Privileged reference/annotation field is forbidden in observed-only inputs: ' + key)
            reject_privileged_fields(item)
    elif isinstance(value, list):
        for item in value:
            reject_privileged_fields(item)


def clean_passages(items):
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError('Observed passages must be a list or null')
    return [{k: deepcopy(p[k]) for k in PASSAGE_KEYS if k in p} if isinstance(p, dict) else p for p in items]


def clean_row(row, include_saved_experiment=False):
    """Allowlist before preparing inputs; malformed excluded data is never read."""
    result = {k: deepcopy(row[k]) for k in ROW_KEYS if k in row}
    result['conversation_history'] = [{k: m[k] for k in ('role', 'content')} for m in
                                      row.get('conversation_history', row.get('history', []))]
    for key in ('selected_passages', 'contexts', 'generation_context', 'reranked',
                'original_retrieved_candidates', 'original_indexed_chunks', 'original_source_documents',
                'original_information_origin'):
        if key in row:
            result[key] = clean_passages(row[key])
    result['trace_status'] = {k: deepcopy(v) for k, v in (row.get('trace_status') or {}).items()
                              if k in {'retrieved_candidates', 'indexed_chunks'}}
    trace = row.get('generation_trace') or {}
    turn = trace.get('turn') or {}
    # Current exports store the literal prompt inputs alongside the native turn.
    # Bind these to the original turn before using them as historical evidence.
    native = 'raw_user_query' in turn
    matched_native = (native and trace.get('status') == 'exact_match' and row.get('id') and 'turn' in row
                      and turn.get('conversation_id') == row.get('id')
                      and str(turn.get('turn')) == str(row.get('turn'))
                      and turn.get('raw_user_query') == row.get('question')
                      and turn.get('answer') == row.get('answer'))
    if matched_native:
        result['matched_native_generation'] = True
        if isinstance(turn.get('retrieval_query'), str) and turn['retrieval_query'].strip():
            result['recorded_retrieval_query'] = turn['retrieval_query']
    history = turn.get('answer_history' if native else 'history')
    result['generation_trace'] = {'status': ('unmatched' if native and not matched_native else trace.get('status')), 'turn': {
        'question': turn.get('raw_user_query' if native else 'question'), 'answer': turn.get('answer'),
        'passages': clean_passages(turn.get('generation_passages' if native else 'passages')), 'history': [
            {k: m[k] for k in ('role', 'content') if k in m} if isinstance(m, dict) else m
            for m in history] if isinstance(history, list) else None}}
    original = row.get('original_reranking_trace')
    if isinstance(original, dict):
        result['original_reranking_trace'] = {
            'selected_passages': clean_passages(original.get('selected_passages')),
            'reranked_candidates': clean_passages(original.get('reranked_candidates', original.get('documents')))}
    if include_saved_experiment:
        for key in ('retrieval_experiment', 'reranking_experiment'):
            experiment = row.get(key)
            if not isinstance(experiment, dict):
                continue
            record = experiment.get('record') or {}
            allowed = ('task_id', 'conversation_id', 'turn', 'question', 'method', 'rewritten_query', 'source_sha256',
                       'candidate_k', 'top_k', 'candidate_file_sha256', 'inference_stage', 'answer_generation_performed')
            copied = {k: deepcopy(record[k]) for k in allowed if k in record}
            for field in ('candidates', 'reranked_candidates', 'selected_passages'):
                if field in record:
                    copied[field] = clean_passages(record[field])
            result[key] = {'record': copied, 'source': {k: v for k, v in (experiment.get('source') or {}).items()
                                                       if k in {'file', 'sha256'}}}
    return result


def boundary_records(chunks, documents):
    result = []
    for chunk in chunks or []:
        for source in documents or []:
            doc_id = chunk.get('doc_id')
            if not doc_id or doc_id not in {source.get('doc_id'), source['chunk_id']}:
                continue
            text, parent = chunk['text'], source['text']
            start = chunk.get('start')
            if type(start) is not int:
                start = parent.find(text)
                if start < 0 or parent.find(text, start + 1) >= 0:
                    continue
            if parent[start:start + len(text)] != text or start < 0:
                continue
            if 'end' in chunk and chunk['end'] != start + len(text):
                continue
            result.append({'chunk_id': 'boundary_' + chunk['chunk_id'], 'text': json.dumps({
                'chunk_id': chunk['chunk_id'], 'source_id': source['chunk_id'], 'start': start,
                'end': start + len(text), 'basis': 'exact original chunk/source match'}, ensure_ascii=False)})
    return result


def prepare_observed(row, include_saved_experiment=False):
    row = clean_row(row, include_saved_experiment)
    question = row.get('question', row.get('original_question'))
    answer = row.get('original_rag_answer', row.get('rag_answer_final', row.get('answer')))
    if not all(b2.text(v) for v in (question, answer)):
        raise ValueError('Observed input needs the original question and original RAG answer')
    base = {'query_id': str(row.get('case_id') or f'{row["method"]}:{row["id"]}#{row["turn"]}'),
            'question': question, 'original_rag_answer': answer,
            'conversation_history': row['conversation_history'], **context_fields(row)}
    prompt_passages = row['generation_trace']['turn']['passages']
    if row.get('matched_native_generation') and prompt_passages is not None:
        # A reranked passage can differ from the text actually sent to generation.
        base['generation_context'] = passages(prompt_passages, 'generation_passages')
    prepared = attach_stages(prepare_case(row, base), row)
    case = observed_case(prepared)
    if 'recorded_retrieval_query' in row:
        case['recorded_retrieval_query'] = row['recorded_retrieval_query']
    # Restore explicit metadata needed to demonstrate original boundaries/ranks.
    for target, field in [('indexed_chunks', 'original_indexed_chunks'),
                          ('original_source_documents', 'original_source_documents'),
                          ('information_origin', 'original_information_origin')]:
        raw = row.get(field)
        converted = passages(raw, field)
        case[target] = None if converted is None else [dict(p, **{k: r[k] for k in ('start', 'end') if k in r})
                                                       for p, r in zip(converted, raw)]
    case['chunk_boundaries'] = boundary_records(case['indexed_chunks'], case['original_source_documents'])
    case['index_complete'] = (case['indexed_chunks'] is not None and
        str(row['trace_status'].get('indexed_chunks', '')).lower().startswith('complete'))
    case['original_reranking_trace'] = row.get('original_reranking_trace')
    if (case.get('saved_experiment') or {}).get('available'):
        case['experiment_reranking_trace'] = row['reranking_experiment']['record']
    case['coverage_protocol'] = 'evidence_only_e1_e16_v1'
    case['evidence_policy']['reference_access'] = 'No role can access reference answers/documents, labels or task answerability.'
    return case


def load_observed_cases(path, count=3, requested_ids=None, include_saved_experiment=False):
    rows = list(iter_case_rows(path))
    if not isinstance(rows, list) or not rows or count < 1:
        raise ValueError('Expected a nonempty Failure_data array and a positive conversation count')
    available = list(dict.fromkeys(str(r['id']) for r in rows))
    chosen = list(dict.fromkeys(requested_ids)) if requested_ids else available[:count]
    if len(chosen) < (len(requested_ids) if requested_ids else count) or any(i not in available for i in chosen):
        raise ValueError('Requested conversations are unavailable')
    cases = [prepare_observed(r, include_saved_experiment) for r in rows if str(r['id']) in chosen]
    if len({c['query_id'] for c in cases}) != len(cases):
        raise ValueError('Observed input has duplicate query IDs')
    return cases


def tagged(source, items):
    return [{'chunk_id': f'{source}:{p["chunk_id"]}', 'text': p['text'], 'source': source,
             **{k: p[k] for k in ('rank', 'doc_id') if k in p}} for p in items or []]


def inventory(source, items, *, complete=None):
    if items is None:
        return []
    return tagged(source, [{'chunk_id': '__inventory__', 'text': json.dumps({
        'record_type': 'observed list inventory, not factual answer evidence',
        'count': len(items), 'ids_in_order': [p['chunk_id'] for p in items], 'complete': complete})}])


def field_pack(case, code):
    stage = RUBRIC[code]['stage']
    records = tagged('original_question', [{'chunk_id': 'current_question', 'text': case['question']}])
    records += tagged('history', [{'chunk_id': str(i), 'text': m['content']} for i, m in enumerate(case['conversation_history'])])
    candidates, selected = case.get('original_retrieved_candidates'), case.get('generation_context')
    execution = 'original_saved_records'
    paired = (case.get('stage_audit') or {}).get('original', {}).get('selection') == 'available'
    complete = str(case.get('trace_status', {}).get('retrieved_candidates', '')).lower().startswith('complete')
    trace = case.get('original_reranking_trace') if paired else None
    experiment = case.get('saved_experiment') or {}
    if stage in {'Retrieval', 'Reranking'} and (candidates is None or stage == 'Reranking' and not paired) and experiment.get('available'):
        candidates, selected, trace = experiment['retrieved'], experiment['selected'], case.get('experiment_reranking_trace')
        execution, complete = experiment['execution_id'], experiment['retrieval_complete']
        paired = trace is not None
    missing = []
    if stage == 'Chunking':
        for source, key in [('indexed_chunks', 'indexed_chunks'), ('source_documents', 'original_source_documents'),
                            ('chunk_boundaries', 'chunk_boundaries')]:
            records += tagged(source, case.get(key))
            if not case.get(key):
                missing.append('Original ' + source.replace('_', ' ') + ' are unavailable.')
    elif stage in {'Retrieval', 'Reranking'}:
        if stage == 'Retrieval' and execution == 'original_saved_records' and case.get('recorded_retrieval_query'):
            records += tagged('retrieval_query', [{'chunk_id': 'executed_query', 'text': case['recorded_retrieval_query']}])
        records += tagged('retrieved_candidates', candidates)
        records += inventory('retrieved_candidates', candidates, complete=complete)
        if candidates is None:
            missing.append('The retrieved candidate list is not recorded for this execution.')
        if code == 'E4':
            if execution != 'original_saved_records' or not case.get('indexed_chunks'):
                missing.append('Matching original indexed evidence is unavailable; a support gap is not a retrieval miss.')
            else:
                records += tagged('indexed_chunks', case['indexed_chunks'])
            if not complete:
                missing.append('Candidate-list completeness is unverified.')
        if stage == 'Reranking':
            records += tagged('selected_context', selected)
            records += inventory('selected_context', selected, complete=paired)
            if not paired or selected is None:
                missing.append('A validated matching before/after reranker trace is unavailable.')
            elif trace is not None:
                records += tagged('reranking_trace', [{'chunk_id': 'recorded_order', 'text': json.dumps(trace, ensure_ascii=False)}])
    else:
        records += tagged('original_answer', [{'chunk_id': 'original_answer', 'text': case['original_rag_answer']}])
        records += tagged('selected_context', selected)
        records += inventory('selected_context', selected)
        if selected is None:
            missing.append('The original selected input is not recorded.')
        if code in {'E10', 'E11', 'E12', 'E13'} and not case.get('evidence_policy', {}).get('selected_context_exact_trace_match'):
            missing.append('Selected passages are not matched to the original generation trace.')
        if code in {'E9', 'E10'}:
            records += tagged('indexed_chunks', case.get('indexed_chunks'))
            records += tagged('source_documents', case.get('original_source_documents'))
            records += inventory('indexed_chunks', case.get('indexed_chunks'), complete=case.get('index_complete'))
        if code == 'E11':
            records += tagged('information_origin', case.get('information_origin'))
            if not case.get('information_origin'):
                missing.append('Information-origin evidence is unavailable; unsupported text does not prove parametric origin.')
    if len({r['chunk_id'] for r in records}) != len(records):
        raise ValueError('Duplicate scoped record IDs, including reserved inventory IDs')
    return {'code': code, 'name': RUBRIC[code]['name'], 'stage': stage, 'scope': 'type_' + stage.lower(),
            'execution': execution, 'provisional': execution != 'original_saved_records',
            'scoped_records': records, 'missing_evidence': missing, 'necessary_conditions': list(RULES[code]),
            'candidate_pool_complete': complete, 'index_complete': case.get('index_complete', False),
            'required_sources': sorted(SOURCES[code] & {r['source'] for r in records}),
            'record_limitations': experiment.get('limitations', []) if execution != 'original_saved_records' else []}


def initial_coverage(case):
    result = {}
    for code in CODES:
        pack = field_pack(case, code)
        result[code] = {'code': code, 'name': pack['name'], 'stage': pack['stage'],
            'execution': pack['execution'], 'provisional': pack['provisional'],
            'result': 'unknown' if pack['missing_evidence'] else 'pending',
            'reason': ' '.join(pack['missing_evidence']) or 'Awaiting independent observed-record attribution.',
            'missing_evidence': pack['missing_evidence'], 'checks': [], 'observations': [],
            'evidence': [], 'probe_ids': [], 'probe_id': None}
    return result


def validate_attribution(value, pack, catalog, probe_ids):
    b2.exact_keys(value, ('code', 'result', 'reason', 'basis', 'inspection', 'inspected_ids',
                          'checks', 'evidence_ids', 'probe_ids', 'observations'))
    code = pack['code']
    if value['code'] != code or value['result'] not in {'supported', 'not_supported', 'unknown', 'not_applicable'}:
        raise ValueError('Return the requested code and an allowed attribution result')
    if not b2.text(value['reason']) or value['inspection'] not in {'complete', 'partial'}:
        raise ValueError('A specific reason and inspection scope are required')
    if value['basis'] not in {'record_comparison', 'ambiguous_request', 'exhaustive_corpus_absence', 'insufficient_records'}:
        raise ValueError('Unknown attribution basis')
    record_ids = {r['chunk_id'] for r in pack['scoped_records']}
    inspected = value['inspected_ids']
    if not isinstance(inspected, list) or any(not isinstance(i, str) or i not in record_ids for i in inspected):
        raise ValueError('inspected_ids must identify actual scoped records')
    if value['inspection'] == 'complete' and set(inspected) != record_ids:
        raise ValueError('A complete inspection must account for every scoped record')
    ids = value['probe_ids']
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in probe_ids for i in ids):
        raise ValueError('Unknown or cross-execution diagnostic probe ID')

    def citations(ids):
        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in catalog for i in ids):
            raise ValueError('Use only the supplied exact citation IDs')
        return [deepcopy(catalog[i]) for i in dict.fromkeys(ids)]

    evidence = citations(value['evidence_ids'])
    context_roles = {r['source'] for r in pack['scoped_records'] if r['source'] in {'original_question', 'history'}
                     and r['chunk_id'] in {q['chunk_id'] for q in evidence}}
    checks = value['checks']
    if not isinstance(checks, list) or [c.get('condition') for c in checks if isinstance(c, dict)] != list(RULES[code]):
        raise ValueError('Assess each necessary condition exactly once, in order')
    all_evidence = list(evidence)
    for check in checks:
        b2.exact_keys(check, ('condition', 'status', 'reason', 'citation_ids'))
        if check['status'] not in {'met', 'not_met', 'unknown'} or not b2.text(check['reason']):
            raise ValueError('Invalid necessary-condition assessment')
        quoted = citations(check['citation_ids'])
        if check['status'] in {'met', 'not_met'} and not quoted:
            raise ValueError('An established condition needs observed source citations')
        if check['status'] in {'met', 'not_met'}:
            roles = context_roles | {r['source'] for r in pack['scoped_records']
                                     if r['chunk_id'] in {q['chunk_id'] for q in quoted}}
            contracts = NEGATIVE_PROOF_ROLES if check['status'] == 'not_met' else PROOF_ROLES
            for alternatives in contracts.get(check['condition'], PROOF_ROLES[check['condition']]):
                if not roles.intersection(alternatives.split('|')):
                    raise ValueError('Condition evidence is missing a required source role: ' + alternatives)
        all_evidence.extend(quoted)
    observations = value['observations']
    if not isinstance(observations, list):
        raise ValueError('observations must be a list')
    for item in observations:
        b2.exact_keys(item, ('description', 'relationship', 'citation_ids'))
        if not b2.text(item['description']) or item['relationship'] not in {'supported', 'contradicted', 'not_found', 'partial', 'unknown'}:
            raise ValueError('Invalid scoped observation')
        quoted = citations(item['citation_ids'])
        if item['relationship'] != 'unknown' and not quoted:
            raise ValueError('An observation needs source citations, including a claim anchor for a support gap')
        all_evidence.extend(quoted)
    result = value['result']
    if pack['missing_evidence'] and result != 'unknown':
        raise ValueError('Missing prerequisite records must remain unknown')
    if result == 'supported' and any(c['status'] != 'met' for c in checks):
        raise ValueError('A positive attribution requires every necessary condition to be established')
    if result == 'not_supported' and (value['inspection'] != 'complete' or not any(c['status'] == 'not_met' for c in checks)):
        raise ValueError('A negative verdict needs complete scoped inspection and a disproved necessary condition')
    if result == 'not_applicable':
        if code not in {'E15', 'E16'} or checks[0]['status'] != 'not_met' or value['inspection'] != 'complete':
            raise ValueError('Only absent temporal/numerical subjects support non-applicability')
    if code in {'E15', 'E16'} and result == 'not_supported' and checks[0]['status'] == 'not_met':
        raise ValueError('An absent temporal/numerical subject is not_applicable, not a correctness verdict')
    required = ({'original_answer'} if result == 'not_applicable' else
                set(pack['required_sources']) if result == 'supported' else set())
    if result != 'unknown':
        used = {r['source'] for r in pack['scoped_records'] if r['chunk_id'] in {c['chunk_id'] for c in all_evidence}}
        if required - used:
            raise ValueError('Missing required original evidence roles: ' + ', '.join(sorted(required - used)))
    if result == 'supported':
        if code == 'E6' and not pack.get('e6_contrast_confirmed', False):
            raise ValueError('E6 needs a completed matching-execution meaning countercheck; unresolved alternatives remain unknown')
        if code == 'E6':
            confirmed = set(pack.get('e6_confirmed_candidate_ids', []))
            for check in checks:
                cited = {catalog[i]['chunk_id'] for i in check['citation_ids']}
                if not confirmed.intersection(cited):
                    raise ValueError('Each positive E6 condition must concern a candidate actually confirmed by the countercheck')
        semantic = {'E4': 'indexed_chunks', 'E5': 'retrieved_candidates', 'E6': 'retrieved_candidates',
                    'E7': 'retrieved_candidates', 'E8': 'selected_context'}.get(code)
        if semantic and not any(c['chunk_id'].startswith(semantic + ':') and not c['chunk_id'].endswith(':__inventory__')
                                for c in all_evidence):
            raise ValueError('A passage relevance/support finding requires actual passage text, not just list metadata')
        if code == 'E3':
            chunks = {c['chunk_id'].partition(':')[2] for c in all_evidence if c['chunk_id'].startswith('indexed_chunks:')}
            same_source = {}
            for record in pack['scoped_records']:
                if record['source'] == 'chunk_boundaries':
                    witness = json.loads(record['text'])
                    if witness['chunk_id'] in chunks:
                        same_source.setdefault(witness['source_id'], set()).add(witness['chunk_id'])
            if not any(len(ids) >= 2 for ids in same_source.values()):
                raise ValueError('A broken cross-chunk link requires both original chunks in the same observed source')
        if code == 'E14' and any(r['source'] == 'history' for r in pack['scoped_records']):
            if not any(c['chunk_id'].startswith('history:') for c in all_evidence):
                raise ValueError('A conversational misalignment finding must inspect recorded history')
    if code == 'E9' and result == 'supported':
        if value['basis'] not in {'ambiguous_request', 'exhaustive_corpus_absence'}:
            raise ValueError('E9 requires established ambiguity or exhaustive corpus absence')
        if value['basis'] == 'exhaustive_corpus_absence' and not pack['index_complete']:
            raise ValueError('Selected/top-k absence does not establish corpus unanswerability')
        if value['basis'] == 'exhaustive_corpus_absence' and 'indexed_chunks' not in used:
            raise ValueError('An exhaustive-corpus finding must cite the recorded indexed corpus or its empty inventory')
    if code == 'E9' and result == 'not_supported' and checks[0]['status'] == 'not_met':
        quoted_ids = {catalog[i]['chunk_id'] for i in checks[0]['citation_ids']}
        roles = {r['source'] for r in pack['scoped_records'] if r['chunk_id'] in quoted_ids}
        if not roles.intersection({'selected_context', 'source_documents', 'indexed_chunks'}):
            raise ValueError('A clear question alone does not establish corpus answerability; cite an answerability witness')
    return {**value, 'evidence': all_evidence}
