"""Per-mechanism citation contracts and independent validation of batch items."""
import json

from . import evidence_guided as b2, type_coverage as typed


SOURCES = {'E4': {'original_question', 'retrieved_candidates', 'indexed_chunks'},
           'E5': {'original_question', 'retrieved_candidates'},
           'E6': {'original_question', 'retrieved_candidates'},
           'E7': {'original_question', 'retrieved_candidates', 'selected_context'},
           'E8': {'original_question', 'retrieved_candidates', 'selected_context'},
           'E9': {'original_question', 'original_answer', 'reference_answer'},
           'E10': {'original_answer', 'selected_context'},
           'E12': {'original_question', 'original_answer', 'selected_context'},
           'E13': {'original_answer', 'selected_context'},
           'E14': {'original_question', 'original_answer', 'selected_context'},
           'E15': {'original_answer', 'selected_context'},
           'E16': {'original_answer', 'selected_context'}}


def required_sources(code, pack, *, not_applicable=False):
    available = {p['source'] for p in pack['scoped_records']}
    required = {'original_answer'} if not_applicable and code in {'E15', 'E16'} else SOURCES.get(code, set())
    return sorted(required & available)


def validate_item(item, pack, probes):
    b2.exact_keys(item, ('code', 'probe_ids', 'review'))
    code = item['code']
    if code not in pack['evaluation_codes']:
        raise ValueError('Unexpected evaluation code')
    ids = item['probe_ids']
    allowed = {p['probe_id'] for p in probes if code in p['check_codes']}
    if (not isinstance(ids, list) or any(not isinstance(p, str) for p in ids)
            or len(ids) != len(set(ids)) or any(p not in allowed for p in ids)
            or item['review']['finding']['result'] != 'unknown' and not ids):
        raise ValueError('A resolved verdict needs applicable actual diagnostic probes')
    review = item['review']
    check_pack = {**pack, 'code': code, 'required_evidence_sources': required_sources(
        code, pack, not_applicable=review['finding']['result'] == 'not_applicable')}
    typed.validate_review(review, {'abstained': False}, check_pack)


def recover_valid_items(attempts, pack, probes):
    """Newest independently valid item wins; invalid/duplicate items stay unknown.

    Uses existing raw responses only, preserving source attempt and failures.
    No citation rewriting, new requests, annotation access or verdict invention.
    """
    accepted, audit = {}, {}
    for number, attempt in enumerate(attempts, 1):
        try:
            value = json.loads(attempt['raw'])
        except (ValueError, KeyError, TypeError):
            continue
        items = value.get('assessments') if isinstance(value, dict) else None
        if not isinstance(items, list):
            continue
        counts = {c: sum(isinstance(i, dict) and i.get('code') == c for i in items)
                  for c in pack['evaluation_codes']}
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get('code'), str) or item.get('code') not in counts:
                continue
            code = item['code']
            try:
                if counts[code] != 1:
                    raise ValueError('Ambiguous duplicate code in batch')
                validate_item(item, pack, probes)
            except (ValueError, TypeError, KeyError) as exc:
                audit.setdefault(code, {})['latest_validation_error'] = str(exc)
                continue
            accepted[code] = item
            audit.setdefault(code, {}).update(accepted_from_attempt=number,
                origin='independently_validated_existing_batch_item')
    return {'assessments': [accepted[c] for c in pack['evaluation_codes'] if c in accepted]}, audit
