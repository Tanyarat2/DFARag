"""Ground E10/E13/E14 in answer claims and E12 in distinct essential omissions."""
import copy
from error_classification.evidence_staged_method.evidence.fact_map import catalog, complete
from .history_evidence import enabled, support_present, audit_sources


def literal_source_matches(case, quote):
    """Find existing source phrases; occurrence does not prove correct application."""
    needle = quote.strip().rstrip('.,;:!?').casefold()
    if len(needle.split()) < 3:
        return []
    matches = []
    for ref, record in catalog(case, 'GH').items():
        pos = record['quote'].casefold().find(needle)
        if pos >= 0:
            start, end = max(0, pos-160), min(len(record['quote']), pos+len(needle)+160)
            matches.append({'ref': ref, 'quote': record['quote'][start:end]})
    return matches


def findings_from_claims(raw, case, facts, trace, *, phase2=False, e10_conversion_guard=False):
    """Validated claim/source/application relations create E10/E12/E13/E14."""
    refs = catalog(case, 'GH')
    answer = case['original_rag_answer']
    errors, findings, assessments = [], [], []
    ids = {f['fact_id'] for f in facts['facts']}
    claims = raw.get('claims')
    omissions = raw.get('omissions')
    if not isinstance(claims, list): claims=[]; errors.append('claims must be a list')
    if not isinstance(omissions, list): omissions=[]; errors.append('omissions must be a list')
    coverage, coverage_errors = [], []
    by_quote = {}
    for n, claim in enumerate(claims):
        if not isinstance(claim, dict): errors.append(f'Claim {n}: must be an object'); continue
        quote, relation = claim.get('answer_quote'), claim.get('relation')
        fact_ids = claim.get('fact_ids')
        local = []
        if not isinstance(quote, str) or not quote.strip() or quote not in answer:
            local.append('answer_quote must be an exact substring of the evaluated RAG answer')
        if relation not in ('supported','unsupported','misapplied','off_question','unknown'):
            local.append('invalid claim/source relation')
        if not isinstance(fact_ids,list) or any(not isinstance(i,str) or i not in ids for i in fact_ids):
            local.append('fact_ids must select mapped aspects'); fact_ids=[]
        if not isinstance(claim.get('reason'),str) or not claim['reason'].strip():
            local.append('give a concrete claim/source comparison')
        matches = claim.get('source_matches')
        if not isinstance(matches,list): matches=[]; local.append('source_matches must be a list')
        evidence = []
        for match in matches:
            ref, span = (match.get('ref'),match.get('quote')) if isinstance(match,dict) else (None,None)
            if not isinstance(ref,str) or ref not in refs or not isinstance(span,str) or not span.strip() or span not in refs[ref]['quote']:
                local.append('source match must select an exact fact from actual generator input')
            else: evidence.append(dict(refs[ref],quote=span,observation=claim.get('reason','Claim/source comparison')))
        history_held = enabled(case) and bool(evidence) and not support_present(case, evidence)
        if history_held and relation in ('supported', 'misapplied', 'off_question'):
            relation = 'unknown'
        if enabled(case):
            from .claim_types import claim_type, availability_review
            kind = claim_type(quote, claim.get('claim_type'))
            claim = dict(claim, claim_type=kind)
            if kind == 'evidence_availability':
                claim['availability_review'] = availability_review(case, trace, fact_ids)
            if relation == 'unsupported' and kind != 'world_fact':
                claim.update(relation_before_claim_type_guard=relation,
                    e10_held_reason='This non-world or unresolved claim needs its own availability/advice assessment, not automatic E10.')
                relation = 'unknown'
            claim['relation'] = relation
        if relation in ('supported','misapplied','off_question') and not evidence:
            local.append('supported/misapplied/off_question needs the actual supplied fact')
        if relation == 'misapplied' and (not isinstance(claim.get('mismatch'),str) or not claim['mismatch'].strip()):
            local.append('misapplied requires a concrete entity/time/event/relation/measure mismatch')
        if relation == 'unsupported':
            if phase2:
                fabrication = claim.get('fabrication') or {}
                if fabrication.get('basis') != 'invented_specific_detail':
                    local.append('E10 requires demonstrated novel factual detail, not source absence alone')
            if claim.get('mismatch') is not None:
                local.append('unsupported cannot claim a supplied-fact mismatch; compare misapplication or unknown')
            if evidence:
                local.append('a selected source fact cannot be treated as no identifiable source; compare supported versus misapplied')
            # A source-map anchor may be only a topic noun. Compare the actual
            # asserted relationship, not the existence of that noun in a source.
            assertion = claim.get('source_claim', quote) if claim.get('source_overlap_candidates') else quote
            occurrences = literal_source_matches(case,assertion) if isinstance(assertion,str) else []
            if occurrences:
                local.append('the asserted phrase occurs in generator input; compare supported versus misapplied using these actual passages: '+str(occurrences))
            supplied = [field for field in ('generation_context','generation_history') if case.get(field) is not None]
            if not supplied or any(not complete(case,field) for field in supplied):
                local.append('incomplete generator input cannot establish unsupported content')
            for field in ('generation_context','generation_history'):
                if case.get(field) is not None:
                    evidence.append({'source':field,'item_id':None,'quote':None,
                        'observation':claim.get('reason','Scoped absence in actual generator input')})
        if relation == 'off_question' and (not isinstance(claim.get('question_mismatch'),str) or not claim['question_mismatch'].strip()):
            local.append('off_question requires the requested need and the different need actually answered')
        guarded = copy.deepcopy(claim)
        if e10_conversion_guard and relation == 'unsupported' and not local:
            from .e10_conversion import review_e10_claim
            decision = review_e10_claim(claim, case, trace, raw.get('requirements', []))
            guarded['e10_conversion_assessment'] = decision
            if decision['status'] != 'defect':
                guarded['relation_before_e10_guard'] = relation
                relation = guarded['relation'] = 'unknown'
        item=guarded
        item.update(validation_errors=local,evidence=evidence)
        if enabled(case):
            item.update(relation=relation, history_grounding_held=history_held,
                        source_evidence_categories=audit_sources(case, evidence))
        assessments.append(item)
        if local:
            errors += [f'Claim {n}: '+e for e in local]
            continue
        evidence.append({'source':'original_rag_answer','item_id':None,'quote':quote,'observation':claim['reason']})
        if relation in ('unsupported','misapplied','off_question'):
            code={'misapplied':'E13','unsupported':'E10','off_question':'E14'}[relation]
            item=dict(copy.deepcopy(guarded), code=code, reason=claim['reason'], evidence=evidence,
                fact_ids=fact_ids, answer_quote=quote, validation_errors=local)
            # The same exact assertion cannot be both invented and sourced misuse.
            key=claim.get('claim_id') or (quote.strip(), claim.get('source_claim', quote).casefold())
            if key not in by_quote or code=='E13': by_quote[key]=item
    findings.extend(by_quote.values())
    if phase2:
        from error_classification.evidence_staged_method.evidence.generation_coverage import normalize_coverage
        coverage, coverage_errors = normalize_coverage(raw, case, facts, assessments)
        raw['normalized_aspect_coverage'] = coverage
        errors.extend(coverage_errors)
        components = {(r['fact_id'], c['component_id']): c for r in coverage for c in r['components']}
        for assessment in assessments:
            # Old saved/stub outputs remain readable. Missing new coverage must
            # not erase an independently grounded E13/E14 assertion.
            if 'component_ids' not in assessment:
                continue
            selected = assessment.get('component_ids')
            if not isinstance(selected, list) or any(not any((fid, cid) in components
                    for fid in assessment.get('fact_ids', [])) for cid in selected):
                # Reconcile the redundant link only when the coverage map itself
                # explicitly selects this claim. No semantic link is invented.
                linked = [cid for (fid,cid), c in components.items() if fid in assessment.get('fact_ids', [])
                    and assessment.get('claim_id') in c.get('claim_ids', []) and not c['validation_errors']]
                assessment['proposed_component_ids'] = copy.deepcopy(selected)
                if linked:
                    assessment['component_ids'] = linked
                    assessment['component_linkage_origin'] = 'explicit_coverage_claim_ids'
                    for finding in findings:
                        if finding.get('claim_id') == assessment.get('claim_id'):
                            finding.update(component_ids=linked, proposed_component_ids=copy.deepcopy(selected),
                                component_linkage_origin='explicit_coverage_claim_ids')
                else:
                    errors.append('Claim component_ids must select its own mapped aspect components')
                    assessment['component_linkage_validation_errors'] = ['Invalid component linkage; independent claim finding retained']
    replaced = {i for f in by_quote.values() for i in f['fact_ids']}
    traces = {f['fact_id']:f for f in trace['facts']}
    behavior_records=raw.get('requirements',[])
    behaviors = {r.get('fact_id'):r for r in (behavior_records if isinstance(behavior_records,list) else []) if isinstance(r,dict) and isinstance(r.get('fact_id'),str)}
    omission_assessments=[]
    if phase2 and any(a.get('relation')=='supported' and not a['validation_errors']
            and a.get('question_relation','answers_request')=='answers_request' for a in assessments):
        # Reuse explicit checked missing components rather than require a second
        # redundant nomination. Eligibility still passes all E12 checks below.
        proposed={(o.get('fact_id'),o.get('component_id')) for o in omissions if isinstance(o,dict)}
        for (fid,cid),component in components.items():
            if ((fid,cid) not in proposed and not component['validation_errors']
                    and component.get('state') in ('partial','omitted')
                    and component.get('generator_support_status')=='sufficient'
                    and str(component.get('missing_information') or '').strip()):
                omissions.append(dict(fact_id=fid,component_id=cid,reason=component['missing_information'],origin='checked_coverage_component'))
    for n,item in enumerate(omissions):
        local=[]
        if not isinstance(item,dict): errors.append(f'Omission {n}: must be an object'); continue
        ident=item.get('fact_id')
        if not isinstance(ident,str) or ident not in ids:
            local.append('select an essential mapped fact_id')
        stage=traces.get(ident,{}).get('generator',{}) if isinstance(ident,str) else {}
        if phase2:
            component = components.get((ident, item.get('component_id')), {})
            if not component or component.get('validation_errors') or component.get('state') not in ('partial', 'omitted'):
                local.append('E12 requires a validated partial/omitted essential component, not an incorrect replacement')
            if component.get('generator_support_status') != 'sufficient' or not component.get('generator_evidence'):
                local.append('E12 needs complete support for this missing information in actual generator passages')
            correct_part = any(a.get('relation') == 'supported' and not a['validation_errors']
                and a.get('question_relation', 'answers_request') == 'answers_request' for a in assessments)
            if not correct_part:
                local.append('E12 requires a correctly answered part of the request')
            conflicting = [a for a in assessments if a.get('relation') in ('misapplied', 'unsupported', 'off_question')
                and not a['validation_errors'] and item.get('component_id') in a.get('component_ids', [])]
            if conflicting:
                local.append('this component is already diagnosed as an incorrect replacement or different need')
            stage = {'evidence': component.get('generator_evidence', [])}
        else:
            if stage.get('status')!='present' or not stage.get('evidence'):
                local.append('E12 needs the essential fact in actual generator input')
            if isinstance(ident,str) and ident in replaced:
                local.append('a wrong replacement for this aspect is already diagnosed; it is not a separate omission')
            if behaviors.get(ident,{}).get('response_behavior')=='answered':
                local.append('the same aspect is marked answered; identify a distinct genuinely omitted aspect')
        if not isinstance(item.get('reason'),str) or not item['reason'].strip(): local.append('give the essential omission reason')
        if enabled(case) and not phase2:
            from .multiturn_reliability import omission_errors
            local.extend(omission_errors(item, case, assessments))
        if enabled(case) and not support_present(case, stage.get('evidence', [])):
            local.append('E12 needs usable support in verified exposed history or current selected passages')
        omission_assessments.append(dict(item,validation_errors=local))
        if local: errors += [f'Omission {n}: '+e for e in local]; continue
        findings.append({'code':'E12','fact_ids':[ident], 'component_ids':[item['component_id']] if phase2 else [],
            'coverage':copy.deepcopy(component) if phase2 else None, 'omission':copy.deepcopy(item),
            'validation_errors':local,'reason':item['reason'],'evidence':copy.deepcopy(stage['evidence'])+[
            {'source':'original_rag_answer','item_id':None,'quote':answer,'observation':'The essential requested aspect is absent from this answer'}]})
    return findings,errors,assessments,omission_assessments
