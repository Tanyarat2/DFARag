"""Qualifier and exact-count checks within the existing generation coverage map."""
import re
from error_classification.evidence_staged_method.evidence.answer_fidelity import numeric_values

DIMENSIONS=('entity','timeframe','relationship','quantity','units')


def count_proof_errors(proof, passages):
    if not isinstance(proof,dict) or proof.get('kind')=='unresolved':return ['Exact total not established in saved generator evidence']
    total=proof.get('total')
    if type(total) is not int or total<0:return ['Exact-count proof requires a nonnegative integer total']
    if not str(proof.get('scope_justification') or '').strip():return ['Explain the counted entity, unit, timeframe and completeness']
    if proof.get('kind')=='explicit_total':
        key=proof.get('total_passage_id')
        passage=passages.get(key) if isinstance(key,str) else None
        if not passage or not numeric_values(str(total))<=numeric_values(passage['quote']):
            return ['Explicit total must occur in an actual generator passage']
    elif proof.get('kind')=='enumeration':
        items=proof.get('items',[])
        if not isinstance(items,list) or len(items)!=total:return ['Enumeration must establish every counted item']
        seen=set()
        for item in items:
            if not isinstance(item,dict):return ['Each counted item needs actual passage evidence']
            name=' '.join(str(item.get('description','')).casefold().split())
            ids=item.get('passage_ids')
            if not name or name in seen or not isinstance(ids,list) or not ids or any(not isinstance(i,str) or i not in passages for i in ids):
                return ['Counted items must be distinct, substantive and supported in actual saved generator passages']
            seen.add(name)
    else:return ['Unknown exact-count proof kind']
    return []


def check_exactness(item, linked, passages):
    """Return constraints, never manufacture source meaning or a failure label."""
    errors=[]
    checks=item.get('qualifier_checks')
    if not isinstance(checks,dict) or any(checks.get(d) not in
            ('preserved','missing','incorrect','unresolved','not_required') for d in DIMENSIONS):
        return ['Coverage needs explicit entity/timeframe/relationship/quantity/unit checks']
    proposed=item.get('state')
    if proposed=='covered' and any(checks[d] in ('missing','incorrect','unresolved') for d in DIMENSIONS):
        item['state']='unresolved'
        item['exactness_notes']=['A supported fragment does not establish the complete qualified requirement']
    required=item.get('required_answer_form');form=item.get('answer_form')
    if required not in ('exact_count','exact_quantity','qualified_fact','summary'):
        errors.append('Unknown required answer form')
    if form not in ('exact','lower_bound','upper_bound','vague','examples','none','other','unresolved'):
        errors.append('Unknown answer form')
    if required=='exact_count':
        # Only inspect linked answer assertions, never gold/source text. This
        # detects explicit bounds even if a model calls them exact.
        text=' '.join(c.get('source_claim',c.get('answer_quote','')) for c in linked)
        if re.search(r'\bat\s+least\b|\bat\s+most\b|\b(?:multiple|several|numerous)\b',text,re.I):
            form='lower_bound' if re.search(r'\bat\s+least\b',text,re.I) else 'upper_bound' if re.search(r'\bat\s+most\b',text,re.I) else 'vague'
            item['observed_answer_form']=form
        compatible=any(c.get('relation')=='supported' for c in linked)
        if form in ('lower_bound','upper_bound','vague','examples') and proposed=='covered':
            if compatible and all(checks[d] in ('preserved','not_required') for d in ('entity','timeframe','relationship','units')):
                item['state']='partial'
                item['missing_information']=item.get('missing_information') or 'The requested exact total is not supplied; the answer gives only a bound or examples.'
            else:item['state']='unresolved'
            item['exactness_notes']=['Compatible bounds/examples do not fully answer an exact-count question']
        if item.get('generator_support_status')=='sufficient':
            proof_errors=count_proof_errors(item.get('exact_count_support'),passages)
            if proof_errors:
                item['proposed_generator_support_status']='sufficient'
                item['generator_support_status']='unresolved'
                item['support_limitations']=proof_errors
    return errors


EXACTNESS_INSTRUCTIONS=(
    '\nCOVERAGE EXACTNESS: For every minimum component return qualifier_checks with entity, timeframe, '
    'relationship, quantity, units each preserved|missing|incorrect|unresolved|not_required. Judge what '
    'the ANSWER conveys, separately from whether a source has the right fact. required_answer_form is '
    'exact_count|exact_quantity|qualified_fact|summary; answer_form is exact|lower_bound|upper_bound|vague|'
    'examples|none|other|unresolved. A true bound or multiple examples is partial for an exact count. '
    'One year is a duration, not one instance. Wrong entity/year/measure does not satisfy the aspect. '
    'Financing raised, investment spent and liabilities reduced are different financial relationships; '
    'matching dollar amounts or jointly citing related chunks does not establish their interchangeability. '
    'Compare each actual source relationship with the complete answer claim, including every input to '
    'a comparison. For exact-count generator availability, exact_count_support is null when unavailable '
    'or not applicable, otherwise {kind:explicit_total|enumeration|unresolved,total,total_passage_id,items,'
    'scope_justification}. Enumeration items are {description,passage_ids}; each DISTINCT counted act '
    'needs actual saved evidence. An ordinal heading 4 alone does not supply missing intermediate acts. '
    'Count the requested unit, not formal charges or years unless requested. Explicit_total needs an '
    'actual total passage and correct unit/entity/time. Do not invent access to missing index chunks. '
    'Use unresolved availability when a complete exact total cannot be established. Keep partial or '
    'omitted coverage even if generator availability is unresolved; that alone is not E12. Existing '
    'E12 requirements still apply: actual sufficient generator support, a correct answer part, and '
    'a separately missing required component. Keep all explanations concise.')
