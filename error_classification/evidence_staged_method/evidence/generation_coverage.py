"""Generation-only component coverage; never changes the upstream fact map/trace.

These are auditable model judgments. Passage occurrence and referential checks do
not certify semantic entailment. No Phase 1.5 verifier or additional call is used.
"""
import copy
from error_classification.evidence_staged_method.evidence.answer_provenance import generator_passages
from error_classification.evidence_staged_method.evidence.fact_map import catalog

COVERAGE_STATES = ('covered', 'partial', 'incorrect', 'omitted', 'unresolved')
GENERATION_POLICY = 'generation_component_coverage_roles_retry_fidelity_exactness_v2'


def normalize_coverage(raw, case, facts, claims):
    rows = raw.get('aspect_coverage')
    ids = {f['fact_id'] for f in facts['facts']}
    by_claim = {c.get('claim_id'): c for c in claims if not c.get('validation_errors')}
    passages, refs = generator_passages(case), catalog(case, 'GH')
    errors, result, seen, components = [], [], set(), set()
    if not isinstance(rows, list): rows = []; errors.append('Return aspect_coverage for every shared fact_id')
    for row in rows:
        if not isinstance(row, dict) or row.get('fact_id') not in ids or row['fact_id'] in seen:
            errors.append('Coverage requires each known fact_id exactly once'); continue
        ident = row['fact_id']; seen.add(ident)
        out, local = [], []
        for component in row.get('components', []) if isinstance(row.get('components'), list) else []:
            if not isinstance(component, dict):
                local.append('Each essential component must be an object'); continue
            item = copy.deepcopy(component); invalid = []
            if not str(item.get('reason') or '').strip() and str(item.get('support_justification') or '').strip():
                item['reason'] = item['support_justification']
                item['reason_origin'] = 'existing_support_justification'
            cid = item.get('component_id')
            if not isinstance(cid, str) or not cid.strip() or cid in components:
                invalid.append('component_id must be globally unique and nonempty')
            else: components.add(cid)
            for field in ('requirement', 'essential_reason', 'reason'):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    invalid.append(field+' must explain this minimum question requirement')
            selected = item.get('claim_ids')
            rejected_links = []
            if not isinstance(selected, list):
                invalid.append('claim_ids must be a list'); selected = []
            else:
                rejected_links = [c for c in selected if not isinstance(c,str) or c not in by_claim]
                item['rejected_claim_links'] = copy.deepcopy(rejected_links)
                selected = [c for c in selected if isinstance(c,str) and c in by_claim]
            linked = [by_claim[c] for c in selected]
            if any(ident not in c.get('fact_ids', []) for c in linked):
                invalid.append('coverage claim must select the same fact_id')
            proposed_state=item.get('state')
            if 'qualifier_checks' in item:
                from error_classification.evidence_staged_method.evidence.coverage_exactness import check_exactness
                invalid.extend(check_exactness(item,linked,passages))
            state = item.get('state')
            # Missing independent links need not erase an established incorrect
            # replacement or supported partial answer. Complete coverage still
            # cannot rely on a missing claim; nor can omission assume it absent.
            if rejected_links and state in ('covered','omitted','unresolved'):
                invalid.append('Incomplete claim links cannot establish complete coverage or omission')
            if state not in COVERAGE_STATES: invalid.append('unknown coverage state')
            if state in ('covered', 'partial') and not any(c.get('relation') == 'supported'
                    and c.get('question_relation', 'answers_request') == 'answers_request' for c in linked):
                invalid.append('covered/partial requires a correctly supported claim answering this need')
            if state == 'incorrect' and not any(c.get('relation') in ('misapplied', 'unsupported') for c in linked):
                invalid.append('incorrect requires a demonstrated incorrect answer claim')
            if state == 'omitted' and selected:
                invalid.append('an omitted component cannot also claim an answer assertion')
            if state in ('partial', 'omitted') and not isinstance(item.get('missing_information'), str):
                invalid.append('partial/omitted requires specific missing information')
            if state in ('partial', 'omitted') and not str(item.get('missing_information') or '').strip():
                invalid.append('identify exactly what remains missing')
            evidence = []
            support = item.get('generator_support', [])
            if not isinstance(support, list): support = []; invalid.append('generator_support must be a list')
            for selection in support:
                key = selection.get('passage_id') if isinstance(selection, dict) else None
                contribution = selection.get('contribution') if isinstance(selection, dict) else None
                if key not in passages or not isinstance(contribution, str) or not contribution.strip():
                    invalid.append('generator support needs an actual passage ID and its semantic contribution'); continue
                passage = passages[key]
                evidence.append(dict(copy.deepcopy(refs[passage['ref']]), quote=passage['quote'],
                    passage_id=key, observation=contribution))
            status = item.get('generator_support_status')
            if status not in ('sufficient', 'partial', 'absent', 'unresolved'):
                invalid.append('generator_support_status must preserve insufficient evidence')
            if status == 'sufficient' and (not evidence or not str(item.get('support_justification') or '').strip()):
                invalid.append('sufficient generator support requires actual passages and complete joint justification')
            item.update(fact_id=ident, valid_claim_ids=selected, proposed_state=proposed_state, state='unresolved' if invalid else state,
                generator_evidence=evidence, validation_errors=invalid, semantic_correctness_verified=False)
            out.append(item); local.extend(invalid)
        if not out: local.append('Provide at least one minimum essential component for this fact')
        states = [c['state'] for c in out]
        aggregate = ('unresolved' if not states or 'unresolved' in states else
            'covered' if all(s == 'covered' for s in states) else
            'omitted' if all(s == 'omitted' for s in states) else
            'incorrect' if all(s == 'incorrect' for s in states) else 'partial')
        result.append(dict(fact_id=ident, state=aggregate, components=out, validation_errors=local))
        errors.extend(f'Coverage {ident}: {e}' for e in local)
    if seen != ids: errors.append('Assess essential-aspect coverage for every shared fact_id')
    return result, errors
