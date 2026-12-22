"""C11 proof consistency checks. These are not a second semantic LLM evaluator."""
import copy
from ..prompts.retrieval_precision import POLICY
from .fact_map import complete


def text(value):return isinstance(value,str) and bool(value.strip())


def _refs(values,refs):
    return isinstance(values,list) and all(isinstance(v,str) and v in refs for v in values)


def _e5(check,case,refs):
    p=check.get('relevance_proof')
    if not isinstance(p,dict):return 'unknown',['Missing independent set-relevance proof']
    if p.get('set_relevance')=='substantive' or p.get('material_effect') in ('isolated_distraction','coverage_gap_only'):
        return 'unsupported',['The proposed basis establishes incomplete coverage or isolated distraction, not material low relevance']
    errors=[]
    if not complete(case,'retrieved_candidates'):errors.append('Complete initial retrieval is not established')
    inspected=p.get('inspected_refs')
    if not _refs(inspected,refs) or set(inspected)!=set(refs):errors.append('Inspect every available initial retrieved passage')
    judgments=p.get('passage_judgments');judgments=judgments if isinstance(judgments,list) else []
    ids=[j.get('ref') for j in judgments if isinstance(j,dict)]
    if (len(ids)!=len(judgments) or any(not isinstance(i,str) for i in ids)
            or len(set(ids))!=len(ids) or set(ids)!=set(refs)):
        errors.append('Independent passage relevance judgments must cover the actual retrieved set exactly once')
    by_id={j.get('ref'):j for j in judgments if isinstance(j,dict) and isinstance(j.get('ref'),str)}
    for j in by_id.values():
        row=refs.get(j.get('ref'))
        if not row or not text(j.get('quote')) or j['quote'] not in row['quote'] or not text(j.get('explanation')):
            errors.append('Passage relevance needs actual cited text and its own explanation')
        if j.get('relevance') not in ('direct','relevant_incomplete','low'):
            errors.append('Unresolved passage relevance cannot establish set-level low relevance')
    poor=p.get('poor_refs');useful=p.get('useful_refs')
    if not _refs(poor,refs) or not poor:errors.append('Identify actual low-relevance passages')
    if not _refs(useful,refs):errors.append('Identify useful evidence separately')
    if _refs(poor,refs) and any(by_id.get(r,{}).get('relevance')!='low' for r in poor):
        errors.append('Poor-evidence refs conflict with their passage judgments')
    if _refs(useful,refs) and set(useful)!={r for r,j in by_id.items() if j.get('relevance') in ('direct','relevant_incomplete')}:
        errors.append('Useful evidence must not be omitted from the set assessment')
    if p.get('set_relevance') not in ('low','mixed'):errors.append('Set-level low relevance is unresolved')
    if p.get('material_effect') not in ('topical_dilution','wrong_information_need') or not text(p.get('materiality_reason')):
        errors.append('An independently explained material relevance effect is required')
    own={e.get('item_id') for e in check.get('evidence',[]) if e.get('source')=='retrieved_candidates'}
    if _refs(poor,refs) and not any(refs[r]['item_id'] in own for r in poor):errors.append('E5 needs its own low-relevance evidence link')
    return ('unknown',errors) if errors else ('supported',[])


def _e6(check,case,refs):
    p=check.get('drift_proof')
    if not isinstance(p,dict):return 'unknown',['Missing independent semantic-mismatch proof']
    if p.get('material_effect') in ('isolated_background','missing_detail_only'):
        return 'unsupported',['Missing detail or isolated background does not establish material semantic drift']
    mismatches=p.get('mismatches');mismatches=mismatches if isinstance(mismatches,list) else []
    if not mismatches:return 'unknown',['No specific different source binding was demonstrated']
    errors=[];valid=[];relations=[]
    own={e.get('item_id') for e in check.get('evidence',[]) if e.get('source')=='retrieved_candidates'}
    for m in mismatches:
        if not isinstance(m,dict):errors.append('Mismatch must be an object');continue
        relation=m.get('binding_relation');relations.append(relation)
        if relation!='different':continue
        key=m.get('evidence_ref');row=refs.get(key) if isinstance(key,str) else None
        issues=[]
        if not row or row['item_id'] not in own:issues.append('Mismatch must link its own actual retrieved evidence')
        if not text(m.get('question_quote')) or m['question_quote'] not in case.get('original_question',''):
            issues.append('Requested binding needs an actual question quotation')
        if not row or not text(m.get('evidence_quote')) or m['evidence_quote'] not in row['quote']:
            issues.append('Different binding needs an actual retrieved-passage quotation')
        if any(not text(m.get(k)) for k in ('surface_match','requested_binding','passage_binding','explanation')):
            issues.append('Explain the surface match, two bindings and why the mismatch matters')
        if m.get('dimension') not in ('entity','event','relationship','timeframe','quantity','unit','information_need'):
            issues.append('A specific semantic dimension is required')
        if m.get('requested_binding')==m.get('passage_binding'):
            issues.append('Identical declared bindings do not demonstrate a mismatch')
        if issues:errors.extend(issues)
        else:valid.append(m)
    if not valid:
        if relations and all(r=='missing' for r in relations):
            return 'unsupported',['An absent binding is not a demonstrated different binding']
        return 'unknown',errors or ['No independently valid semantic mismatch remains']
    # An invalid sibling must not remove a separate valid mismatch.
    if p.get('material_effect')!='wrong_binding_competition' or not text(p.get('materiality_reason')):
        return 'unknown',['Material contribution to retrieval drift is not established']
    return 'supported',errors


def normalize(raw,case,refs):
    from ..pipeline.staged import resolve_checks
    result=resolve_checks(raw,case,['E5','E6'],refs)
    result.update(policy=POLICY,raw=copy.deepcopy(raw),semantic_correctness_verified=False)
    for code,verify in [('E5',_e5),('E6',_e6)]:
        check=result['checks'].setdefault(code,dict(status='unknown',reason='No check supplied',evidence=[]))
        proposed=check.get('status')
        own_errors=[e for e in result['validation_errors'] if e.startswith(code+':')]
        if proposed=='no_defect':
            state,issues=('unsupported',[]) if complete(case,'retrieved_candidates') else (
                'unknown',['Incomplete initial retrieval cannot establish a whole-set negative judgment'])
        elif proposed!='defect' or own_errors:state,issues='unknown',own_errors or ['Model did not establish the failure']
        else:state,issues=verify(check,case,refs)
        check.update(proposed_status=proposed,support_state=state,contract_notes=issues,
            status={'supported':'defect','unsupported':'no_defect','unknown':'unknown'}[state],
            causal_contribution=dict(status='not_assessed',reason='Failure existence is assessed here; the primary selector must separately link it to the observed answer.'),
            limitations=copy.deepcopy(result.get('limitations',[])),semantic_correctness_verified=False)
    if all(result['checks'][c]['support_state']=='supported' for c in ('E5','E6')) and not text(result.get('independent_basis')):
        for c in ('E5','E6'):
            result['checks'][c].update(status='unknown',support_state='unknown')
            result['checks'][c]['contract_notes'].append('Coexisting E5/E6 mechanisms need an independent-basis explanation')
    return result
