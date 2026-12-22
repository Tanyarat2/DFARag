"""MTRAG claim-type safeguards and separate evidence-availability diagnostics.

These checks never emit E4/E7/E10 or certify semantic absence. Existing stage
assessments and validators own those decisions. Uncertain exemptions stay unknown.
"""
import copy
import re

from .clarifications import clarification_only, clarification_spans

CLAIM_TYPES = ('world_fact', 'evidence_availability', 'generic_advice', 'clarification_request')
INSTRUCTIONS = (
    'CLAIM TYPES: Distinguish world_fact, evidence_availability, generic_advice and '
    'clarification_request. Split factual assertions embedded in advice or attached to a disclaimer '
    'into their own claims. A statement that evidence lacks an answer is a claim about input '
    'availability, not automatically invented world content. Check selected passages, verified exposed '
    'history, initial retrieval and authoritative index support separately. Additional retrieval/index/'
    'reference records are evaluator evidence, never extra generator passages. Reference/gold absence '
    'does not prove corpus absence. If supplied generator evidence contradicts an absence statement, '
    'cite the exact supplied fact and demonstrate its misuse under the existing generation taxonomy. '
    'If evidence is only in initial retrieval, do not pretend the generator received it. E4 still '
    'requires essential indexed support and a complete initial retrieval miss. E7 still uses its '
    'existing document-loss threshold. Never convert an absence acknowledgement directly to E4, E7 '
    'or E10. Source absence for generic advice such as consult the documentation is not factual '
    'fabrication. E10 requires an identifiable factual assertion unsupported in complete allowed '
    'generator input. Assess separate invented details independently. For a correct or unresolved '
    'absence statement without positive source evidence use application=unknown and '
    'comparison.verdict=not_established|uncertain; do not invent a positive citation. '
)

_AVAILABILITY = re.compile(
    r'\b(?:information|evidence|details|data|support|price|date|year|amount|process|answer)\b'
    r'.{0,240}\b(?:not\s+(?:directly\s+|explicitly\s+|specifically\s+)?'
    r'(?:provided|available|given|stated|specified|established|supported|detailed|found|address)|'
    r'(?:does|do|did)\s+not\s+(?:directly\s+)?(?:provide|contain|state|specify|establish|support|address)|'
    r'(?:is|are|was|were)\s+(?:missing|unavailable|absent|unknown))\b'
    r'|\bno\s+(?:[\w*-]+\s+){0,5}(?:information|evidence|details|data|support|price|date|year|amount)\b'
    r'|\b(?:cannot|can\x27t|unable\s+to)\s+(?:answer|determine|establish|find|confirm)\b'
    r'|\b(?:retrieved|selected|supplied|provided)\s+(?:documents?|passages?|sources?|context)\b'
    r'.{0,100}\b(?:does|do)\s+not\s+(?:provide|contain|state|specify|establish|support|mention)\b', re.I)
_MIXED = re.compile(r';|[.!?]\s+\w|\b(?:but|because|therefore|so)\b|,\s+(?:and|however)\b', re.I)
_GENERIC = re.compile(
    r'^(?:if\s+(?:you\s+are\s+)?using\s+(?:a\s+)?specific\s+(?:database|tool)(?:\s+or\s+tool)?\s*,\s*)?'
    r'(?:please\s+)?(?:consult|read|review|check|refer\s+to)\s+'
    r'(?:(?:its|the|your)\s+)?(?:official\s+)?documentation'
    r'(?:\s+(?:for|on|about)\s+[\w /-]+)?[.!?]?$', re.I)
_ASSERTION_IN_ADVICE = re.compile(
    r'\d|\b(?:because|since|which|that|is|are|was|were|has|have|must|will|always|never|'
    r'guarantees?|supports?|requires?|deletes?|returns?)\b', re.I)


def has_availability_claim(text):
    return isinstance(text, str) and bool(_AVAILABILITY.search(text))


def claim_type(quote, proposed=None):
    """Protect clear request/absence forms; never trust an arbitrary exemption tag."""
    text = quote.strip() if isinstance(quote, str) else ''
    if clarification_only(text, clarification_spans(text)):
        return 'clarification_request'
    clean = re.sub(r'^\s*(?:however|additionally)[,\s]+', '', text, flags=re.I)
    # A genus initial such as C. tschudii is not a second sentence. Only this
    # local classification view is normalized; stored spans remain exact.
    clause_shape = re.sub(r'\b([A-Z])\.(?=\s+[a-z])', r'\1', clean)
    if has_availability_claim(clean) and not _MIXED.search(clause_shape):
        return 'evidence_availability'
    if _GENERIC.fullmatch(clean) and not _ASSERTION_IN_ADVICE.search(clean):
        return 'generic_advice'
    # A model exemption outside the conservative forms is not verified. Retain
    # the mapped claim as unresolved instead of inventing E10 or hiding the span.
    if proposed in (*CLAIM_TYPES, 'unresolved') and proposed != 'world_fact':
        return 'unresolved'
    return 'world_fact'


def add_claim_types(shape):
    item = shape['schema']['properties']['claims']['items']
    item['properties']['claim_type'] = {'type': 'string', 'enum': list(CLAIM_TYPES)}
    if 'claim_type' not in item['required']:
        item['required'].append('claim_type')
    return shape


def availability_evidence(case):
    """Actual evaluator sets, kept outside the generator selector namespace."""
    from .fact_map import catalog
    initial = catalog(case, 'R')
    retrieved_ids = {record['item_id'] for record in initial.values()}
    return dict(initial_retrieval=initial,
        additional_indexed_records={key: value for key, value in catalog(case, 'I').items()
                                   if value['item_id'] not in retrieved_ids},
        reference_evidence_evaluator_only=catalog(case, 'S'),
        gold_answer_evaluator_only=case.get('gold_answer'),
        index_scope=case.get('trace_status', {}).get('indexed_chunks'),
        warning='Do not use these records as generator sources. Observed indexed units do not establish a complete index.')


def availability_review(case, trace, fact_ids):
    """Report existing validated trace states, without automatic label conversion."""
    from ..validation.validator import check_citation
    rows = []
    for item in (trace or {}).get('facts', []):
        if fact_ids and item.get('fact_id') not in fact_ids:
            continue
        stages = {}
        for stage in ('generator', 'retrieval', 'indexed'):
            record = item.get(stage) or {}
            evidence = [copy.deepcopy(e) for e in record.get('evidence', [])
                        if isinstance(e, dict) and check_citation(e, case) is None]
            stages[stage] = dict(status=record.get('status', 'unknown'), evidence=evidence,
                                 reason=record.get('reason'))
        rows.append(dict(fact_id=item.get('fact_id'), requirement=item.get('requirement'), **stages))
    return dict(scope='Separate actual generator, initial retrieval and indexed evidence; no automatic E-label.',
        requirements=rows, semantic_absence_verified=False,
        note='Trace states are existing stage judgments, not proof that this entire availability assertion is true. Unknown index support remains unknown.')
