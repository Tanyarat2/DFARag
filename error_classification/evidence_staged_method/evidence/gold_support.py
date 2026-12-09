"""Annotated gold-chunk recall diagnostics, independent of semantic E4 coverage."""
import copy

POLICY = 'all_annotated_gold_support_chunks_v1'


def is_gold_chunk_diagnostic(record):
    return isinstance(record, dict) and (
        record.get('policy') in (POLICY, 'annotated_gold_chunk_recall_v1')
        or record.get('origin') in ('annotated_gold_support_chunk_coverage', 'annotated_gold_chunk_recall_diagnostic')
        or record.get('diagnostic_only') is True)


def gold_chunk_recall(case):
    """Keep historical membership counts without exporting an E4 decision."""
    result = gold_support_assessment(case)
    if result is None:
        return None
    result['coverage_status'] = result.pop('e4_status')
    result.update(policy='annotated_gold_chunk_recall_v1', origin='annotated_gold_chunk_recall_diagnostic',
                  diagnostic_only=True)
    result['reason'] = result['reason'].replace('all are required.', 'coverage is diagnostic only.')
    return result


def gold_support_assessment(case):
    """Historical strict chunk-coverage calculation; never an active E4 rule.

    Use gold_chunk_recall() in current classification. Historical return fields
    remain readable for saved outputs and diagnostic compatibility.

    Full and partial excerpt overlaps both count. Saved coverage booleans are
    ignored: membership is recomputed against the actual initial candidates.
    """
    chunks = case.get('indexed_chunks')
    has_flags = isinstance(chunks, list) and any(
        isinstance(c, dict) and 'contains_gold_supporting_excerpt' in c for c in chunks)
    if not has_flags and 'gold_supporting_excerpt_matches' not in case:
        return None
    errors, indexed, required = [], {}, set()
    if not isinstance(chunks, list):
        errors.append('Indexed reference chunks are missing'); chunks = []
    for chunk in chunks:
        if not isinstance(chunk, dict) or chunk.get('chunk_id') is None:
            errors.append('Indexed chunks need actual chunk IDs'); continue
        chunk_id = str(chunk['chunk_id'])
        if chunk_id in indexed or not isinstance(chunk.get('text'), str) or not chunk['text'].strip():
            errors.append(f'{chunk_id}: duplicate ID or missing indexed text'); continue
        indexed[chunk_id] = chunk
        if has_flags:
            flag = chunk.get('contains_gold_supporting_excerpt')
            if not isinstance(flag, bool): errors.append(f'{chunk_id}: gold-support flag is missing or invalid')
            elif flag: required.add(chunk_id)
            elif chunk.get('gold_excerpt_matches'):
                errors.append(f'{chunk_id}: excerpt matches disagree with its gold-support flag')
    matches = case.get('gold_supporting_excerpt_matches')
    if 'gold_supporting_excerpt_matches' in case:
        if not isinstance(matches, list):
            errors.append('Gold excerpt mapping is missing or invalid'); matches = []
        mapped = set()
        for excerpt in matches:
            if not isinstance(excerpt, dict) or excerpt.get('status') != 'located':
                errors.append('A gold supporting excerpt has unresolved chunk locations'); continue
            locations = []
            for document in excerpt.get('document_matches') or []:
                for occurrence in document.get('occurrences') or []:
                    locations.extend(occurrence.get('chunk_ids') or [])
            if not locations:
                errors.append('A located gold supporting excerpt has no indexed chunk IDs')
            mapped.update(str(chunk_id) for chunk_id in locations)
        if has_flags and mapped != required:
            errors.append('Gold excerpt locations and indexed gold-support flags disagree')
        required.update(mapped)
    for chunk_id in sorted(required - indexed.keys()):
        errors.append(f'{chunk_id}: gold-support chunk is absent from the supplied index')
    candidates = case.get('retrieved_candidates')
    complete = (isinstance(candidates, list) and
                str((case.get('trace_status') or {}).get('retrieved_candidates', '')).lower().startswith('complete'))
    observed = {}
    for item in candidates if isinstance(candidates, list) else []:
        if isinstance(item, dict) and item.get('chunk_id') is not None:
            observed.setdefault(str(item['chunk_id']), []).append(item)
        else:
            errors.append('Retrieved candidates need actual chunk IDs')
    requirements, present, missing, unknown = [], [], [], []
    for chunk_id in sorted(required & indexed.keys()):
        chunk = indexed[chunk_id]
        evidence = [{'source': 'indexed_chunks', 'item_id': chunk_id, 'quote': chunk['text'],
                     'observation': 'Annotated gold-supporting chunk; full or partial excerpt overlap counts'}]
        retrieved = observed.get(chunk_id, [])
        equivalent_text = next((item for item in retrieved if isinstance(item.get('text'), str)
            and item['text'].split() == chunk['text'].split()), None)
        if equivalent_text is not None:
            coverage = 'present'; present.append(chunk_id)
            reason = f'Gold-supporting chunk {chunk_id} occurs in initial retrieval with its indexed text.'
            evidence.append({'source': 'retrieved_candidates', 'item_id': chunk_id,
                'quote': equivalent_text['text'], 'observation': reason})
        elif retrieved:
            coverage = 'unknown'; unknown.append(chunk_id)
            reason = f'Chunk {chunk_id} has the same ID but conflicting or missing retrieved text.'
            errors.append(reason)
        elif complete:
            coverage = 'missing'; missing.append(chunk_id)
            reason = f'Annotated gold-supporting chunk {chunk_id} is absent from complete initial retrieval.'
            evidence.append({'source': 'retrieved_candidates', 'item_id': None, 'quote': None,
                             'observation': reason})
        else:
            coverage = 'unknown'; unknown.append(chunk_id)
            reason = f'Chunk {chunk_id} is not observed, but initial retrieval is incomplete or missing.'
        requirements.append({'requirement': f'Retrieve gold-supporting chunk {chunk_id}',
            'chunk_id': chunk_id, 'coverage': coverage, 'reason': reason,
            'supporting_fact': chunk['text'], 'evidence': evidence})
    gold_unanswerable = (isinstance(case.get('gold_answer'), str) and
                        case['gold_answer'].strip().casefold().rstrip('.!?') == 'unable to answer')
    no_targets = not required and not errors and gold_unanswerable
    decision = ('unknown' if errors or unknown or (not required and not no_targets)
                else 'failure' if missing else 'pass')
    reason = (f'Initial retrieval contains {len(present)}/{len(required)} annotated gold-supporting chunks; '
              f'all are required. Missing: {missing}.')
    if no_targets: reason = 'The gold reference is Unable to answer and supplies no gold-support chunks; E4 has no retrieval targets.'
    if decision == 'unknown': reason += ' Gold-support coverage is unresolved: ' + '; '.join(errors or ['incomplete retrieval or no located support targets'])
    return {'policy': POLICY, 'origin': 'annotated_gold_support_chunk_coverage',
        'status': 'needs_review' if decision == 'unknown' else 'completed',
        'e4_status': decision, 'applicability': 'no_gold_support_targets' if no_targets else 'gold_support_chunk_coverage',
        'reason': reason, 'requirements': requirements, 'required_chunk_ids': sorted(required),
        'retrieved_support_chunk_ids': present, 'missing_chunk_ids': missing,
        'unknown_chunk_ids': unknown, 'required_count': len(required), 'retrieved_count': len(present),
        'coverage_fraction': len(present) / len(required) if required else None,
        'required_coverage_fraction': 1.0, 'includes_partial_excerpt_chunks': True,
        'validation_errors': errors, 'annotation_provenance': copy.deepcopy(
            (case.get('pipeline_metadata') or {}).get('reference_chunk_provenance')),
        'scope': 'Supplied annotated reference/index chunks and saved initial retrieval; not corpus-wide semantic recall',
        'causal_attribution': False, 'semantic_correctness_verified': False}
