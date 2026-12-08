"""Opt-in E10 admission checks; absence of support alone is not fabrication.

This reuses the existing claim, limitation, stage-trace and generator records.
It performs no inference and does not decide E12/E13 or alter upstream coverage.
"""
import re

POLICY = 'e10_conversion_guard_v1'
INSTRUCTIONS = (
    '\nE10 CONVERSION GUARD: Unsupported is not automatically fabricated. For every '
    'claim return fabrication={basis,new_detail_quote,justification,alternatives_considered}. '
    'Use invented_specific_detail only for a specific new factual assertion in this '
    'individual claim, after checking ALL actual generator/history records, valid '
    'paraphrases, joint support, question/history premises, inferences and identifiable '
    'source misuse. new_detail_quote must be an exact answer substring belonging to '
    'this claim, not a different assertion sharing its span. Use source_absence_only '
    'when only lack of a supporting passage is established, uncertain when the '
    'mechanism cannot be established, and not_applicable for supported claims or '
    'accurate context limitations. A statement that information is absent from the '
    'provided context concerns the inspected context; it does not need a passage '
    'explicitly announcing its own absence. Use the existing requirements limitation '
    'fields accurately, with exact limitation_quote. Do not generalize absence in '
    'the supplied context to the whole corpus or the real world. If the fact is '
    'actually supplied, inspect the existing omission/misinterpretation rules using '
    'that evidence; do not automatically call the absence statement E10. Keep '
    'uncertainty when saved context or semantic evidence is insufficient.\n'
)


def _assertion(text):
    """Narrow span alignment, not semantic entailment or source support."""
    if not isinstance(text, str):
        return []
    text = re.sub(r'^\s*(?:but|and|however)\b[\s,:;]*', '', text or '', flags=re.I)
    return re.findall(r'\w+', text.casefold())


def review_e10_claim(claim, case, trace, requirements=()):
    from .fact_map import catalog, complete

    def decision(status, kind, reason, **extra):
        return dict(policy=POLICY, claim_id=claim.get('claim_id'), status=status,
                    kind=kind, reason=reason, **extra)

    quote = claim.get('answer_quote')
    if not isinstance(quote, str) or not quote.strip() or quote not in case.get('original_rag_answer', ''):
        return decision('unknown', 'invalid_answer_span', 'The proposed error is not anchored in the actual answer.')
    supplied = [f for f in ('generation_context', 'generation_history') if case.get(f) is not None]
    refs = catalog(case, 'GH')
    complete_input = bool(supplied) and all(complete(case, f) for f in supplied)
    inspected = claim.get('inspected_refs')
    full_inspection = (isinstance(inspected, list) and all(isinstance(r, str) for r in inspected)
                       and set(inspected) == set(refs))
    ids = claim.get('fact_ids') or []
    if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
        return decision('unknown', 'invalid_aspect_links', 'The claim needs valid individual aspect links.')
    requirements = requirements if isinstance(requirements, list) else []
    requirements = {r.get('fact_id'): r for r in requirements if isinstance(r, dict)}
    matched = []
    for ident in ids or requirements:
        r = requirements.get(ident, {})
        limitation = r.get('limitation_quote')
        if (r.get('acknowledged_limitation') is True and isinstance(limitation, str)
                and limitation.strip() and limitation in quote
                and _assertion(quote) == _assertion(limitation)):
            matched.append(ident)
    recovered = not ids and len(matched) == 1
    if recovered:
        # Reuse a pre-existing unique requirement-to-exact-answer-span link.
        # Do not invent a fact or require the source-map paraphrase to be verbatim.
        ids = matched[:]
    # The scope cue is only used to recognize a narrowly scoped legacy claim.
    # Truth of the absence is checked separately against the complete saved trace.
    scoped = bool(re.search(r'\b(?:provided|supplied|given|available)\s+(?:context|passages|documents|text)\b', quote, re.I))
    if matched and set(matched) == set(ids) and scoped:
        if not complete_input or not full_inspection:
            return decision('unknown', 'context_limitation', 'The saved generator input or its inspection is incomplete; the absence statement cannot be verified.')
        rows = {r.get('fact_id'): r for r in (trace or {}).get('facts', [])}
        states = [rows.get(i, {}).get('generator', {}).get('status', 'unknown') for i in ids]
        if ((trace or {}).get('status') == 'completed' and states and all(s == 'missing' for s in states)
                and claim.get('source_status') == 'not_found'
                and not claim.get('source_matches') and not claim.get('additional_counterevidence')):
            return decision('no_defect', 'verified_context_limitation',
                'The answer accurately acknowledges a missing requirement in the complete supplied generator input. This is not an invented factual detail.',
                fact_ids=ids, inspected_refs=list(refs), generator_states=states,
                aspect_link_origin='existing_exact_limitation_quote' if recovered else 'mapped_fact_ids',
                semantic_correctness_independently_verified=False)
        return decision('unknown', 'context_limitation',
            'The absence assertion is not established by the saved generator trace. Supplied or uncertain support must be assessed under the existing E12/E13 rules; it is not automatically E10.',
            fact_ids=ids, generator_states=states)
    if not complete_input or not full_inspection:
        return decision('unknown', 'incomplete_inspection', 'E10 needs inspection of the complete actual generator/history input.')
    if claim.get('source_status') != 'not_found' or (claim.get('comparison') or {}).get('verdict') != 'not_established':
        return decision('unknown', 'unestablished_mechanism', 'A specific fabricated addition has not been distinguished from supplied evidence or uncertainty.')
    proof = claim.get('fabrication')
    proof = proof if isinstance(proof, dict) else {}
    detail = proof.get('new_detail_quote')
    if (proof.get('basis') != 'invented_specific_detail' or not isinstance(detail, str)
            or not detail.strip() or not _assertion(detail) or detail not in quote
            or any(not isinstance(proof.get(k), str) or not proof[k].strip()
                   for k in ('justification', 'alternatives_considered'))):
        return decision('unknown', 'unestablished_fabrication',
            'Source absence alone does not establish E10. An explicit invented detail and claim-specific justification are required.')
    # When several assertions share an answer span, do not borrow another
    # assertion's invented detail. Ambiguous paraphrased bindings stay unresolved.
    proposition = claim.get('source_claim') or quote
    if _assertion(detail) and not any(
            _assertion(proposition)[i:i + len(_assertion(detail))] == _assertion(detail)
            for i in range(len(_assertion(proposition)) - len(_assertion(detail)) + 1)):
        return decision('unknown', 'unbound_added_detail', 'The proposed fabricated detail is not bound to this individual mapped assertion.')
    if claim.get('source_matches') or claim.get('additional_counterevidence'):
        return decision('unknown', 'unresolved_source_relationship', 'Resolve actual claim-specific source evidence before accepting fabrication.')
    return decision('defect', 'explicit_fabrication_judgment',
        'The existing assessment explicitly identifies an invented factual detail in this claim after full-context inspection. Semantic correctness remains a model judgment.',
        new_detail_quote=detail, justification=proof['justification'],
        alternatives_considered=proof['alternatives_considered'], inspected_refs=list(refs),
        semantic_correctness_independently_verified=False)
