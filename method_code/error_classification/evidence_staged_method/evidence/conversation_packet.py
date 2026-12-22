"""Text-only retrospective context, with execution exposure kept separate.

This module performs no retrieval, semantic inference, label assignment or I/O.
Reference answers are opt-in evaluator data, never implicit generator evidence.
"""
import copy

POLICY = 'mtrag_textual_context_current_evidence_v1'
MODES = ('question_only', 'reference_qa', 'generated_qa', 'mixed', 'unknown')


def reference_history(row, history, target):
    """Accept explicit prior references only, aligned to recorded user messages.

    No documents, current gold variants, other records or annotations are loaded.
    A caller must provide the reference source; its factual correctness is not
    certified here. Unknown extra fields (including historical documents) drop.
    """
    supplied = row.get('reference_history', [])
    if not isinstance(supplied, list):
        raise ValueError('reference_history must be a list')
    result, seen = [], set()
    for item in supplied:
        turn = item.get('turn_id') if isinstance(item, dict) else None
        if type(turn) is not int or not 1 <= turn < target or turn in seen:
            raise ValueError('Reference history needs unique preceding turn IDs; no target/future turns')
        index = 2 * (turn - 1)
        if index >= len(history) or item.get('question') != history[index]['content']:
            raise ValueError('Reference history question must match its recorded preceding user turn')
        if (not isinstance(item.get('gold_answer'), str) or not item['gold_answer'].strip()
                or not isinstance(item.get('provenance'), str) or not item['provenance'].strip()):
            raise ValueError('Reference history requires answer text and explicit source provenance')
        result.append({key: copy.deepcopy(item[key]) for key in
                       ('turn_id', 'question', 'gold_answer', 'provenance')})
        seen.add(turn)
    return sorted(result, key=lambda item: item['turn_id'])


def _mode(records, complete, origins=None):
    if not complete:
        return 'unknown'
    exposed = [r for r in records if r['exposure'] == 'exposed']
    assistants = [r for r in exposed if r['role'] == 'assistant']
    if not assistants:
        return 'question_only'
    # Origin is explicit provenance, never inferred from equality with gold.
    kinds = {(origins or {}).get(str(r['history_message_index']), 'generated_answer') for r in assistants}
    users = {r['history_message_index'] for r in exposed if r['role'] == 'user'}
    if any(r['history_message_index'] - 1 not in users for r in assistants):
        return 'mixed'
    return 'reference_qa' if kinds == {'reference_answer'} else (
        'generated_qa' if kinds == {'generated_answer'} else 'mixed')


def build_packet(case, references=None, retrieval_proof=None, answer_origins=None):
    from .history_evidence import verify_exposure
    metadata = case['pipeline_metadata']
    history = case.get('conversation_history') or []
    references = copy.deepcopy(references or [])
    origins = copy.deepcopy(answer_origins or {})
    if not isinstance(origins, dict) or any(
            not isinstance(k, str) or not k.isdigit() or not 0 <= int(k) < len(history)
            or history[int(k)]['role'] != 'assistant' or v not in ('reference_answer', 'generated_answer')
            for k, v in origins.items()):
        raise ValueError('History answer origins must type actual preceding assistant messages')
    for index, origin in origins.items():
        if origin == 'reference_answer':
            turn = int(index) // 2 + 1
            if not any(r['turn_id'] == turn and r['gold_answer'] == history[int(index)]['content'] for r in references):
                raise ValueError('Reference-origin messages require aligned explicit reference provenance')
    generation = copy.deepcopy(case['history_evidence']['messages'])
    row = dict(case_id=case['case_id'], task_id=metadata.get('task_id'), turn=metadata['target_turn'],
               question=case['original_question'], answer=case['original_rag_answer'], history=history,
               selected_passages=case.get('generation_context'), retrieved_documents=case.get('retrieved_candidates'))
    if retrieval_proof is not None and (not isinstance(retrieval_proof, dict)
            or retrieval_proof.get('stage') != 'retrieval'
            or retrieval_proof.get('kind') != 'recorded_chat_messages'):
        raise ValueError('Retrieval exposure needs its own recorded retrieval-stage prompt, not a generator reconstruction')
    states = verify_exposure(row, retrieval_proof)
    retrieval = [dict(m, exposure=state) for m, state in zip(generation, states)]
    history_complete = metadata.get('history_status') == 'complete'
    complete = {'generation': case['history_evidence']['exposure_complete'],
                'retrieval': history_complete and retrieval_proof is not None and 'unknown' not in states}
    # Empty preceding history on a verified first turn needs no exposure proof.
    if not history and metadata['target_turn'] == 1 and history_complete:
        complete = dict(generation=True, retrieval=True)
    refs = {r['turn_id']: r for r in references}
    previous = []
    for index in range(0, len(history), 2):
        turn = index // 2 + 1
        assistant = history[index + 1]['content'] if index + 1 < len(history) else None
        previous.append(dict(turn_id=turn, question=history[index]['content'], rag_answer=assistant,
            assistant_origin=origins.get(str(index + 1), 'generated_answer'),
            gold_answer=refs.get(turn, {}).get('gold_answer'),
            gold_provenance=refs.get(turn, {}).get('provenance'),
            exposure={stage: {'question': records[index]['exposure'],
                              'answer': records[index + 1]['exposure'] if index + 1 < len(records) else 'unknown'}
                      for stage, records in [('retrieval', retrieval), ('generation', generation)]}))
    return dict(policy=POLICY, reference_history=references,
        reference_history_status='complete' if len(references) == metadata['target_turn'] - 1 else 'partial_or_missing',
        previous_turns=previous, history_mode={stage: _mode(records, complete[stage], origins)
            for stage, records in [('retrieval', retrieval), ('generation', generation)]},
        actual_rag_input={
            'retrieval_history': [m for m in retrieval if m['exposure'] == 'exposed'],
            'generation_history': copy.deepcopy(case.get('generation_history', [])),
            'exposure_complete': complete,
            'trace_status': {stage: 'verified' if complete[stage] else 'unknown_or_partial' for stage in complete}},
        retrieval_history_evidence=copy.deepcopy(retrieval_proof), history_answer_origins=origins,
        historical_documents_loaded=False,
        current_turn_fields=['original_question', 'rewritten_question', 'original_rag_answer', 'gold_answer',
                             'retrieved_candidates', 'generation_context', 'source_documents', 'indexed_chunks', 'trace_status'])


def validate_packet(case):
    """Rebuild optional packet at the boundary; legacy prepared cases still work."""
    packet = case.get('conversation_context')
    if packet is None:
        return
    row = {'reference_history': packet.get('reference_history')}
    refs = reference_history(row, case.get('conversation_history') or [], case['pipeline_metadata']['target_turn'])
    expected = build_packet(case, refs, packet.get('retrieval_history_evidence'), packet.get('history_answer_origins'))
    if packet != expected:
        raise ValueError('Conversation context differs from verified textual/exposure projection')


def interpretation_diagnostics(case, resolution):
    """Do not fabricate an actual-input interpretation when required text is missing."""
    packet = case.get('conversation_context') or build_packet(case)
    required = []
    for evidence in resolution.get('evidence', []) + resolution.get('constraints', []) + resolution.get('corrections', []):
        if evidence not in required:
            required.append(evidence)
    result = {}
    for stage in ('retrieval', 'generation'):
        records = packet['actual_rag_input'][stage + '_history']
        exposed = {r['history_message_index'] for r in records}
        complete = packet['actual_rag_input']['exposure_complete'][stage]
        missing, uncertain, matching_origins = [], [], []
        for item in required:
            index = item.get('message_index')
            present = type(index) is int and index in exposed and item.get('source') != 'reference_history'
            if item.get('source') == 'reference_history' and type(item.get('turn_id')) is int:
                origin_index = 2 * item['turn_id'] - 1
                origin = next((r for r in records if r['history_message_index'] == origin_index), None)
                if (origin is not None and isinstance(item.get('quote'), str)
                        and item['quote'].strip() == origin['text'].strip()):
                    present = True
                    matching_origins.append(dict(reference_turn_id=item['turn_id'],
                        actual_history_message_index=origin_index, actual_record_id=origin['id'],
                        quote=item['quote'], interpretation_only=True,
                        observation='The complete reference answer equals an independently exposed answer for the same turn; reference provenance itself is not promoted to generator evidence.'))
            if not present:
                (missing if complete else uncertain).append(copy.deepcopy(item))
        resolved = resolution.get('status') == 'resolved'
        established = resolved and not missing and not uncertain
        result[stage] = dict(status='resolved' if established else 'unknown',
            information_need=resolution.get('information_need') if established else None,
            required_context_missing=True if missing else (None if uncertain or not resolved else False),
            missing_context=missing, exposure_unresolved=uncertain, matching_actual_origins=matching_origins,
            reason='All cited context is available to this stage.' if established else
                   'Intended meaning does not establish what this stage could infer; required context is missing or exposure/scope is unresolved.')
    return dict(reference_resolved_question=resolution.get('information_need'),
                original_question=case['original_question'], actual_input_interpretations=result)


def cross_turn_diagnostics(case, resolution, source_map=None):
    """Conservative diagnostics: textual discrepancy/repetition cannot prove causation."""
    packet = case.get('conversation_context') or build_packet(case)
    interpretations = interpretation_diagnostics(case, resolution)
    supporting = list(resolution.get('evidence', []))
    turns = sorted({e.get('turn_id', e['message_index'] // 2 + 1 if type(e.get('message_index')) is int else None)
                    for e in supporting} - {None})
    actual = interpretations['actual_input_interpretations']['generation']
    exposed_assistants = [m for m in packet['actual_rag_input']['generation_history'] if m['role'] == 'assistant']
    all_exposure = packet['actual_rag_input']['exposure_complete']['generation']
    status = 'not_applicable' if all_exposure and not exposed_assistants else 'unknown'
    possible, discrepancies = [], []
    for turn in packet['previous_turns']:
        if turn['gold_answer'] is None or turn['rag_answer'] is None:
            continue
        equal = turn['gold_answer'].strip() == turn['rag_answer'].strip()
        discrepancies.append(dict(turn_id=turn['turn_id'], status='text_identical' if equal else 'text_differs_semantics_unverified'))
        if equal or turn['assistant_origin'] != 'generated_answer' or turn['exposure']['generation']['answer'] != 'exposed':
            continue
        ident = f"history_assistant_{2 * turn['turn_id'] - 1}"
        for claim in (source_map or {}).get('claims', []):
            for match in claim.get('source_matches', []):
                citation = match.get('evidence') or {}
                if ((match.get('ref') == 'H:' + ident or citation.get('item_id') == ident)
                        and isinstance(match.get('quote'), str) and match['quote'].strip()
                        and match['quote'] in turn['rag_answer']
                        and match['quote'] in case['original_rag_answer']):
                    possible.append(dict(turn_id=turn['turn_id'], quote=match['quote'],
                        reference_answer=turn['gold_answer'], observation='Mapped exposed historical origin differs textually from reference; falsity and causal influence require independent review.'))
    if possible:
        status = 'possible'
    elif exposed_assistants and discrepancies and all(d['status'] == 'text_identical' for d in discrepancies) and all_exposure:
        status = 'not_detected'
    return dict(policy=POLICY, context_dependency=bool(supporting) if resolution.get('status') == 'resolved' else None,
        referenced_turn_ids=turns, context_resolution_status=(resolution.get('status')
            if resolution.get('status') in ('resolved', 'ambiguous') else 'unknown'),
        legacy_resolution_status=resolution.get('status'),
        required_context_missing=actual['required_context_missing'],
        missing_context_source='preceding_reference_or_dialogue' if actual['missing_context'] else None,
        previous_answer_available_to_rag=bool(exposed_assistants) if all_exposure else None,
        history_mode=packet['history_mode'], error_propagation=status, possible_origin_turn=None,
        possible_origin_turns=sorted({p['turn_id'] for p in possible}),
        supporting_evidence=supporting, propagation_observations=possible,
        historical_answer_comparisons=discrepancies,
        causal_origin_established=False, **interpretations)


def prompt_context(case):
    """Small evaluator-only routing guide; no prior document collections."""
    packet = case.get('conversation_context') or build_packet(case)
    resolution = (case.get('_classification_context') or {}).get('resolution') or {}
    return dict(policy=POLICY, history_mode=packet['history_mode'],
        reference_history=packet['reference_history'], reference_history_status=packet['reference_history_status'],
        actual_input_interpretations=interpretation_diagnostics(case, resolution)['actual_input_interpretations'],
        policy_note='Reference answers and unexposed RAG outputs support retrospective interpretation only. '
                    'Missing history is a diagnostic, never an automatic E-code. Examine actual stage input before causal attribution. '
                    'Textual agreement/difference across answers does not prove correctness or propagation.')
