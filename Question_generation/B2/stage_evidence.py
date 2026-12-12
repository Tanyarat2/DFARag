"""Inspect saved upstream records without substituting them for original generator evidence."""
import hashlib
import json


EXPERIMENT_SCOPES = {'experiment_retrieval', 'experiment_selection'}
UPSTREAM_SCOPES = EXPERIMENT_SCOPES | {'retrieval_review', 'selection_review'}


def _records(items, name):
    if not isinstance(items, list):
        raise ValueError(f'{name} is not a recorded list')
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or not isinstance(item.get('text'), str):
            raise ValueError(f'{name} needs recorded passage text')
        chunk_id = item.get('chunk_id') or item.get('id')
        if not chunk_id:
            raise ValueError(f'{name} needs explicit passage IDs')
        record = {'chunk_id': str(chunk_id), 'text': item['text']}
        for key in ('title', 'doc_id'):
            if isinstance(item.get(key), str):
                record[key] = item[key]
        record['rank'] = item.get('retrieval_rank', i)
        if type(record['rank']) is not int or record['rank'] < 1:
            raise ValueError(f'{name} needs positive integer ranks')
        result.append(record)
    if len({p['chunk_id'] for p in result}) != len(result):
        raise ValueError(f'{name} contains duplicate IDs')
    return result


def saved_experiment(row):
    """Check task identity, candidate membership/ranks, and selected text before pairing."""
    retrieval = row.get('retrieval_experiment')
    reranking = row.get('reranking_experiment')
    if not isinstance(retrieval, dict) or not isinstance(reranking, dict):
        return {'available': False, 'status': 'missing', 'limitations': ['A paired saved retrieval/reranking record is unavailable.']}
    try:
        before, after = retrieval['record'], reranking['record']
        if not isinstance(before, dict) or not isinstance(after, dict):
            raise ValueError('Saved experiment records must be objects')
        for key in ('task_id', 'conversation_id', 'turn', 'question', 'method', 'rewritten_query', 'source_sha256'):
            if key not in before or before[key] != after.get(key):
                raise ValueError(f'Saved retrieval and reranking disagree on {key}')
        if (str(before['conversation_id']) != str(row['id']) or before['question'] != row['question']
                or str(before['turn']) != str(row.get('dataset_turn', row['turn']))
                or str(before['method']).lower() != str(row['method']).lower()):
            raise ValueError('Saved experiment belongs to a different evaluated turn/method')
        candidates = _records(before.get('candidates'), 'experiment candidates')
        selected = _records(after.get('selected_passages'), 'experiment selected passages')
        by_id = {p['chunk_id']: p for p in candidates}
        ordered = after.get('reranked_candidates')
        if not isinstance(ordered, list) or len(ordered) != len(candidates):
            raise ValueError('Incomplete saved reranking membership')
        if any(not isinstance(p, dict) or type(p.get('rerank_rank')) is not int for p in ordered):
            raise ValueError('Reranking requires explicit integer ranks')
        ranked = sorted(ordered, key=lambda p: p['rerank_rank'])
        rank_ids = [str(p.get('id') or p.get('chunk_id')) for p in ranked]
        if set(rank_ids) != set(by_id) or len(set(rank_ids)) != len(rank_ids):
            raise ValueError('Reranking candidate IDs differ from the saved retrieved pool')
        if [p['rerank_rank'] for p in ranked] != list(range(1, len(ranked) + 1)):
            raise ValueError('Reranking order is missing or ambiguous')
        if any(p.get('retrieval_rank') != by_id[cid]['rank'] for p, cid in zip(ranked, rank_ids)):
            raise ValueError('Original retrieval ranks disagree across the saved pair')
        top_k = after.get('top_k')
        if type(top_k) is not int or top_k < 1 or len(selected) != top_k:
            raise ValueError('Saved selected list does not match its recorded cutoff')
        if [p['chunk_id'] for p in selected] != rank_ids[:top_k]:
            raise ValueError('Selected passages do not match the saved reranking cutoff/order')
        if any(p['text'] != by_id[p['chunk_id']]['text'] for p in selected):
            raise ValueError('Saved selected text differs from its retrieved candidate')
        for i, p in enumerate(selected, 1):
            p['rank'] = i
        candidate_k = before.get('candidate_k')
        complete = (type(candidate_k) is int and len(candidates) == candidate_k
                    and sorted(p['rank'] for p in candidates) == list(range(1, candidate_k + 1)))
        source = retrieval.get('source') or {}
        rerank_source = reranking.get('source') or {}
        digest = source.get('sha256')
        expected = after.get('candidate_file_sha256')
        lineage = bool(digest and expected and digest == expected)
        limitations = ['This is a later saved experiment, not the original RAG execution; its findings do not establish original-answer causation.']
        if not lineage:
            limitations.append('Candidate-file hash is missing or differs from the reranking record. Record IDs/ranks/text match, but exact file lineage is unverified.')
        if not complete:
            limitations.append('Completeness of the saved candidate pool is unverified.')
        identity = {'task_id': before['task_id'], 'candidate_sha256': digest, 'rerank_sha256': rerank_source.get('sha256')}
        return {'available': True, 'status': 'matched_saved_records' if lineage else 'matched_records_lineage_unverified',
                'execution_id': 'saved-experiment:' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16],
                'original_execution': False, 'lineage_verified': lineage, 'retrieval_complete': complete,
                'retrieved': candidates, 'selected': selected,
                'provenance': {'retrieval': {k: source.get(k) for k in ('file', 'sha256')},
                               'reranking': {k: rerank_source.get(k) for k in ('file', 'sha256')},
                               'reranking_candidate_sha256': expected, 'task_id': before['task_id'],
                               'inference_stage': after.get('inference_stage'),
                               'reranker_model': (after.get('reranker') or {}).get('model'),
                               'answer_generation_performed': after.get('answer_generation_performed')},
                'limitations': limitations}
    except (KeyError, ValueError, TypeError) as exc:
        return {'available': False, 'status': 'invalid_pair', 'limitations': [str(exc)]}


def membership_metrics(reference, retrieved, selected=None):
    """Exact reference-passage IDs, not inferred semantic relevance or document identity."""
    gold = {p['chunk_id'] for p in reference or []}
    found = {p['chunk_id'] for p in retrieved or []} & gold
    retained = {p['chunk_id'] for p in selected or []} & gold if selected is not None else set()
    lost = found - retained if selected is not None else set()
    return {'unit': 'reference_passage_id', 'reference_ids': sorted(gold),
            'retrieved_reference_ids': sorted(found) if retrieved is not None else None,
            'missing_reference_ids': sorted(gold - found) if retrieved is not None else None,
            'selected_reference_ids': sorted(retained) if selected is not None else None,
            'dropped_reference_ids': sorted(lost) if retrieved is not None and selected is not None else None,
            'reference_recall': len(found) / len(gold) if gold and retrieved is not None else None,
            'lost_fraction': len(lost) / len(found) if found and selected is not None else None,
            'top_three_reference_ids': [p['chunk_id'] for p in (selected or [])[:3] if p['chunk_id'] in gold],
            'document_mapping_verified': bool(gold) and all(p.get('doc_id') for p in (reference or []) + (retrieved or []) + (selected or [])),
            'semantic_relevance': 'requires scoped review; ID absence is not semantic absence'}


def attach_stages(case, row):
    experiment = saved_experiment(row)
    case['saved_experiment'] = experiment
    # An actual reranker trace is required; the final generator context alone is not one.
    original_trace = row.get('original_reranking_trace')
    original_reranking = False
    if isinstance(original_trace, dict) and case['evidence_policy']['selected_context_exact_trace_match']:
        try:
            candidates = _records(row.get('original_retrieved_candidates'), 'original candidates')
            selected = _records(original_trace.get('selected_passages'), 'original selected')
            ranked = sorted(original_trace['reranked_candidates'], key=lambda p: p['rerank_rank'])
            ids = [str(p.get('chunk_id') or p.get('id')) for p in ranked]
            candidate_text = {p['chunk_id']: p['text'] for p in candidates}
            original_reranking = (
                len(ids) == len(candidates) and len(set(ids)) == len(ids)
                and set(ids) == set(candidate_text)
                and all('text' not in p or p['text'] == candidate_text[cid] for cid, p in zip(ids, ranked))
                and [p['rerank_rank'] for p in ranked] == list(range(1, len(ids) + 1))
                and ids[:len(selected)] == [p['chunk_id'] for p in selected]
                and [(p['chunk_id'], p['text']) for p in selected]
                == [(p['chunk_id'], p['text']) for p in case['generation_context']]
                and all(p['text'] == candidate_text[p['chunk_id']] for p in selected))
        except (KeyError, ValueError, TypeError, StopIteration):
            original_reranking = False
    case['stage_audit'] = {
        'original': {'retrieval': 'available' if case.get('original_retrieved_candidates') is not None else 'missing',
                     'selection': 'available' if original_reranking and case.get('original_retrieved_candidates') is not None else 'missing before/after reranker trace',
                     'generation_context': 'available' if case.get('generation_context') is not None else 'missing',
                     'metrics': membership_metrics(case.get('reference_documents'), case.get('original_retrieved_candidates'),
                                                  case.get('generation_context'))},
        'saved_experiment': {'status': experiment['status'], 'available': experiment['available'],
                             'original_answer_causation': 'not established',
                             'metrics': membership_metrics(case.get('reference_documents'), experiment['retrieved'], experiment['selected'])
                             if experiment['available'] else None},
        'chunking': 'unresolved without original indexed chunks/source boundaries',
        'parametric_origin': 'unresolved without observable information-origin evidence'}
    case['evidence_policy']['later_retrieval_experiments'] = 'available only in separate saved-experiment scopes; excluded from original-answer classification'
    return case


def upstream_scopes(case):
    def tagged(source, records):
        return [{'chunk_id': f'{source}:{p["chunk_id"]}', 'text': p['text'], 'source': source,
                 'original_chunk_id': p['chunk_id'], **({'rank': p['rank']} if 'rank' in p else {})} for p in records or []]
    question = tagged('original_question', [{'chunk_id': 'current_question', 'text': case['question']}])
    references = tagged('reference_documents', case.get('reference_documents'))
    candidates = case.get('original_retrieved_candidates')
    scopes = {'retrieval_review': None if candidates is None else question + tagged('retrieved_candidates', candidates) + references,
              'selection_review': None, 'experiment_retrieval': None, 'experiment_selection': None}
    if candidates is not None and case.get('stage_audit', {}).get('original', {}).get('selection') == 'available':
        scopes['selection_review'] = question + tagged('retrieved_candidates', candidates) + tagged('selected_context', case.get('generation_context')) + references
    experiment = case.get('saved_experiment') or {}
    if experiment.get('available'):
        before = question + tagged('experiment_retrieved', experiment['retrieved'])
        scopes['experiment_retrieval'] = before + references
        scopes['experiment_selection'] = before + tagged('experiment_selected', experiment['selected']) + references
    return scopes


def experiment_findings(case, turns):
    experiment = case.get('saved_experiment') or {}
    if not experiment.get('available'):
        return {'status': experiment.get('status', 'not_enabled'), 'original_answer_causation': 'not established', 'findings': []}
    metrics = case['stage_audit']['saved_experiment']['metrics']
    indications = []
    if metrics['lost_fraction'] is not None and metrics['lost_fraction'] >= .5:
        indications.append('E7')
    if metrics['retrieved_reference_ids'] and len(experiment['selected']) == 5 and len(set(metrics['top_three_reference_ids'])) < 2:
        indications.append('E8')
    return {'status': 'provisional_observations', 'execution_id': experiment['execution_id'],
            'original_answer_causation': 'not established', 'metrics': metrics,
            'threshold_indications': indications,
            'policy': 'Passage-ID analogues of current numeric E7/E8 rules, not accepted document-level or causal labels. Semantic annotation rules require relevance review.',
            'limitations': experiment['limitations'] + ['Reference-passage ID counts do not independently establish document mapping, semantic relevance, or the original failure cause.'],
            'semantic_probe_observations': [{'question': t['question'], 'scope': t['evidence_scope'],
                'answer': t['response'], 'verification': t.get('evidence_verification')}
                for t in turns if t.get('evidence_scope') in EXPERIMENT_SCOPES]}
