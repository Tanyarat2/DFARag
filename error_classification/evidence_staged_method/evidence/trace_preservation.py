"""Opt-in normalization of existing legacy trace replies, with no model calls.

Quote integrity and model-assessed sufficiency are separate. These bounded checks
cannot prove arbitrary entailment; accepted semantic judgments retain that limit.
"""
import copy
import re
from error_classification.evidence_staged_method.evidence.fact_map import catalog, complete
from error_classification.evidence_staged_method.evidence.answer_fidelity import answer_only_arithmetic

POLICY = 'preserve_stage_trace_evidence_v1'
STAGES = [('indexed', ('indexed_chunks',)), ('retrieval', ('retrieved_candidates',)),
          ('generator', ('generation_context', 'generation_history'))]
CURRENCY = r'(?:(?<![A-Za-z])(?:USD|GBP|EUR|JPY|CHF|CAD|AUD|CNY|INR)(?![A-Za-z])|US\$|[$£€])'
COMPARISON = re.compile(r'\b(compar(?:e|ison|ing)|larger|greater|higher|smaller|lower|difference|versus|vs\.?)\b', re.I)


def currencies(text):
    aliases = {'$':'DOLLAR','US$':'DOLLAR','USD':'DOLLAR','£':'GBP','€':'EUR'}
    return {aliases.get(v.upper(),v.upper()) for v in re.findall(CURRENCY,str(text),re.I)}


def currency_gap(fact, evidence):
    """Require a cited comparison basis; never assume an external FX rate.

    This checks presence of a basis, not general financial entailment. A declared
    numerical derivation is separately checked below. Bare '$' is a dollar marker,
    not a factual inference that the document specifies US dollars.
    """
    text = fact.get('requirement','')+' '+str(fact.get('expected_answer') or '')
    if not COMPARISON.search(text): return None
    quoted = ' '.join(e['quote'] for e in evidence)
    markers = currencies(str(fact.get('expected_answer') or '')) | currencies(quoted)
    if len(markers) < 2: return None
    num = r'\d[\d,]*(?:\.\d+)?'
    # Deliberately bounded syntax: an actual quoted rate, not a plausible reason
    # or mere mention of two currencies. Unrecognized bases remain unresolved.
    direct = CURRENCY+r'\s*'+num+r'\s*(?:=|equals|is worth)\s*'+CURRENCY+r'\s*'+num
    per = num+r'\s*'+CURRENCY+r'\s*(?:per|/)\s*'+CURRENCY
    if not re.search(direct,quoted,re.I) and not re.search(per,quoted,re.I):
        return 'Cross-currency comparison lacks a validated cited conversion/bound basis; amounts alone do not establish the comparison.'
    return None


def normalize_preserved_trace(raw, case, facts):
    refs = catalog(case,'IRGH')
    items = raw.get('traces') if isinstance(raw,dict) else None
    ids = [f['fact_id'] for f in facts.get('facts',[])]
    errors, proposals, conflicted = [], {}, set()
    if not isinstance(items,list):
        errors.append('Trace each fact_id exactly once');items=[]
    for row in items:
        ident = row.get('fact_id') if isinstance(row,dict) else None
        if not isinstance(ident,str) or ident not in ids or ident in proposals or ident in conflicted:
            if isinstance(ident,str) and ident in proposals:
                proposals.pop(ident);conflicted.add(ident)
            errors.append('Unknown or duplicate trace fact_id');continue
        proposals[ident]=row
    if set(proposals)!=set(ids): errors.append('Trace each fact_id exactly once')
    result=[];details={}
    for fact in facts.get('facts',[]):
        ident=fact['fact_id'];row=dict(fact_id=ident,requirement=fact['requirement']);details[ident]={}
        for stage,fields in STAGES:
            p=proposals.get(ident,{}).get(stage)
            p=copy.deepcopy(p) if isinstance(p,dict) else {}
            status=p.get('status');reason=p.get('reason');issues=[];rejected=[]
            available={k:v for k,v in refs.items() if v['source'] in fields}
            evidence=[];matches=[]
            def cite(value):
                ref=value.get('ref') if isinstance(value,dict) else None
                quote=value.get('quote') if isinstance(value,dict) else None
                if (not isinstance(ref,str) or ref not in available or not isinstance(quote,str)
                        or not quote.strip() or quote not in available[ref]['quote']):
                    rejected.append(dict(proposed=copy.deepcopy(value),reason='Not an actual quotation from this stage'))
                    return None
                citation=dict(copy.deepcopy(available[ref]),quote=quote,
                    observation=reason if isinstance(reason,str) and reason.strip() else 'Raw stage evidence; sufficiency unresolved')
                # Preserve every selected actual record, including members of an
                # incomplete AND set. A valid citation is not an established set.
                evidence.append(citation);matches.append(copy.deepcopy(value))
                return len(evidence)-1
            explicit=p.get('support_sets')
            groups=[]
            if explicit is None:
                proposed_matches=p.get('matches')
                if not isinstance(proposed_matches,list):
                    proposed_matches=[];issues.append('matches must be a list')
                groups=[dict(set_id='raw_joint',matches=proposed_matches,reason=reason)] if proposed_matches else []
            elif isinstance(explicit,list):
                groups=explicit
            else: issues.append('support_sets must be a list')
            sets=[];seen=set()
            required={c.get('component_id') for c in fact.get('components',[]) if isinstance(c,dict) and c.get('component_id')}
            for n,group in enumerate(groups):
                group=copy.deepcopy(group) if isinstance(group,dict) else {}
                sid=group.get('set_id',f'raw_{n}');local=[]
                if not isinstance(sid,str) or not sid or sid in seen:local.append('Unique set_id required')
                if isinstance(sid,str):seen.add(sid)
                members=group.get('matches',group.get('passages'))
                if not isinstance(members,list) or not members:
                    members=[];local.append('A sufficient set needs actual cited members')
                indices=[]
                for m in members:
                    index=cite(m)
                    if index is None:local.append('Invalid AND member; remaining members do not establish this set')
                    else:indices.append(index)
                if not isinstance(group.get('reason'),str) or not group['reason'].strip():local.append('Sufficiency explanation required')
                if group.get('sufficiency') in ('partial','unknown','unresolved','insufficient') or group.get('missing_components'):
                    local.append('The set explicitly does not cover the whole aspect')
                if required and explicit is not None:
                    covered=group.get('component_ids')
                    if not isinstance(covered,list) or not all(isinstance(c,str) for c in covered) or set(covered)!=required:
                        local.append('Declared component coverage is incomplete or invalid')
                sets.append(dict(set_id=sid,evidence_indices=indices,reason=group.get('reason'),
                    citation_valid=bool(members) and len(indices)==len(members),
                    integrity_valid=not local,validation_issues=local,semantic_correctness_verified=False))
            # Explicit OR sets, rather than the flat compatibility list, determine
            # sufficiency. Retain any additional raw matches as citations only.
            if explicit is not None:
                for m in p.get('matches',[]) if isinstance(p.get('matches'),list) else []:
                    if m not in matches:cite(m)
            if status not in ('present','missing','unknown','partial','unresolved'):
                issues.append('Invalid or absent raw stage status')
            if not isinstance(reason,str) or not reason.strip():issues.append('Concrete raw assessment reason required')
            if facts.get('status')!='completed' or fact.get('validation_errors'):
                issues.append('Source aspect mapping is unresolved or invalid')
            valid=[s for s in sets if s['integrity_valid']]
            if status=='present' and not valid:issues.append('No complete citation-valid sufficient support set')
            if p.get('missing_components') or p.get('sufficiency') in ('partial','unknown','unresolved','insufficient'):
                issues.append('Raw assessment does not establish complete aspect coverage')
            # Optional arithmetic records are existing model data, never invented
            # here. Do not require literal expected-answer overlap: counts,
            # paraphrases and ordinary model-assessed inferences remain possible.
            derivations=p.get('derivations',[])
            if not isinstance(derivations,list):issues.append('derivations must be a list');derivations=[]
            for d in derivations:
                basis=d.get('basis_refs') if isinstance(d,dict) else None
                usable=isinstance(basis,list) and bool(basis) and all(isinstance(x,str) for x in basis)
                by_basis={}
                if usable:
                    for key in basis:
                        by_basis[key]=[e for e in evidence if e['item_id']==key or
                            (key in available and e['item_id']==available[key]['item_id'])]
                selected=[e for values in by_basis.values() for e in values]
                if (not usable or not all(by_basis.values())
                        or not answer_only_arithmetic(d.get('expression'),' '.join(e['quote'] for e in selected),str(d.get('result')))):
                    issues.append('Declared numerical derivation is not validated by its actual quoted operands')
            if status=='present':
                # Each OR alternative is assessed separately; invalid alternatives
                # cannot poison another independently sufficient valid set.
                for s in valid:
                    gap=currency_gap(fact,[evidence[i] for i in s['evidence_indices']])
                    if gap:s['integrity_valid']=False;s['validation_issues'].append(gap)
                valid=[s for s in sets if s['integrity_valid']]
                if not valid and sets:issues.append('No sufficient set survives aspect-basis validation')
            normalized=status if status in ('present','missing','unknown') else 'unknown'
            if status=='missing':
                if evidence:
                    issues.append('Raw absence includes answer-bearing matches; these may be partial support, so complete absence is unresolved.')
                anchor=fact.get('supporting_text')
                if isinstance(anchor,str) and anchor.strip() and any(anchor in v['quote'] for v in available.values()):
                    issues.append('Raw absence conflicts with a provisional source anchor occurring here; quote occurrence establishes neither complete support nor complete absence.')
                supplied=[f for f in fields if case.get(f) is not None]
                if not supplied or not all(complete(case,f) for f in supplied):
                    issues.append('Incomplete saved stage cannot establish absence')
            if issues:normalized='unknown'
            established=[s['set_id'] for s in valid] if normalized=='present' else []
            normalized_reason=(('Coverage unresolved: '+ '; '.join(issues)+ ' Raw assessment: ') if issues else '')+(reason or 'Raw stage assessment is unresolved.')
            details[ident][stage]=dict(status=normalized,reason=normalized_reason,raw_reason=reason,
                evidence=evidence,origin=POLICY,raw_status=status,
                coverage_status='partial' if status=='partial' else normalized,
                support_sets=sets,established_by=established,
                normalization_issues=issues,rejected_citations=rejected,
                quote_validity='invalid_or_mixed' if rejected else 'valid' if evidence else 'not_cited',
                sufficiency='model_assessed_complete' if normalized=='present' else 'not_established',
                semantic_correctness_verified=False)
            row[stage]={k:copy.deepcopy(details[ident][stage][k]) for k in ('status','reason','evidence','origin')}
        result.append(row)
    return dict(policy=POLICY,status='needs_review' if errors else 'completed',facts=result,
                validation_errors=errors,normalization_details=details,semantic_correctness_verified=False)
