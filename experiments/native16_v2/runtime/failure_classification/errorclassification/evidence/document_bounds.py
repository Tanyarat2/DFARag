"""Conservative document-membership bounds; numeric E4/E7/E8 rules are unchanged.

An exact corpus passage certifies its document. Summary ancestry supplies an
upper bound only: a descendant fact need not survive the summary. A definite
threshold outcome is usable even when some memberships remain uncertain.
"""
from __future__ import annotations

POLICY = 'verified_corpus_document_bounds_v2'

def enabled(case):
    return case.get('pipeline_metadata', {}).get('document_membership_enrichment', {}).get('policy') == POLICY

def membership(case, field, items=None):
    records = case.get(field) if items is None else items
    trace = str(case.get('trace_status', {}).get(field, '')).lower()
    certain, possible = set(), set()
    complete = isinstance(records, list) and trace.startswith('complete')
    for item in records or []:
        if not isinstance(item, dict):
            complete = False
            continue
        bounds = item.get('document_identity_bounds')
        if not isinstance(bounds, dict) or bounds.get('verified') is not True:
            complete = False
            continue
        low, high = set(bounds.get('certain_doc_ids', [])), set(bounds.get('possible_doc_ids', []))
        if not low <= high or bounds.get('upper_bound_complete') is not True:
            complete = False
            continue
        certain.update(low);possible.update(high)
    return certain, possible, complete

def coverage(case, *, field='retrieved_candidates', items=None):
    refs = case.get('gold_source_documents') or []
    gold = {str(item.get('doc_id', item.get('id'))) for item in refs
            if isinstance(item, dict) and item.get('doc_id', item.get('id')) is not None}
    identity = case.get('pipeline_metadata', {}).get('document_membership_enrichment', {})
    references_verified = identity.get('reference_passages_verified') is True
    low, high, complete = membership(case, field, items)
    low &= gold
    high = high & gold if complete else set(gold)
    missing = gold - high
    if not gold or not references_verified:
        status, failed = 'unknown', None
    elif gold <= low:
        status, failed = 'complete', False
    elif complete and missing:
        status, failed = 'incomplete', True
    else:
        status, failed = 'unknown', None
    exact = bool(gold and references_verified and complete and low == high)
    return {'status':status, 'policy':POLICY, 'e4_failure':failed,
        'gold_document_ids':sorted(gold), 'retrieved_gold_document_ids':sorted(low),
        'possibly_retrieved_gold_document_ids':sorted(high),
        'missing_document_ids':sorted(missing) if references_verified and complete else [],
        'possibly_missing_document_ids':sorted(gold-low),
        'recall':len(low)/len(gold) if exact else None,
        'recall_bounds':([len(low)/len(gold),len(high)/len(gold)] if gold and references_verified else None),
        'membership_upper_bound_complete':complete,
        'summary_policy':'Ancestry is possible document representation, never proof of preserved factual support.'}

def reranking(case):
    retrieved = coverage(case)
    selected = coverage(case, field='generation_context')
    top = coverage(case, field='generation_context', items=(case['generation_context'][:3]
        if isinstance(case.get('generation_context'), list) else None))
    rl=set(retrieved['retrieved_gold_document_ids']);ru=set(retrieved['possibly_retrieved_gold_document_ids'])
    sl=set(selected['retrieved_gold_document_ids']);su=set(selected['possibly_retrieved_gold_document_ids'])
    tl=set(top['retrieved_gold_document_ids']);tu=set(top['possibly_retrieved_gold_document_ids'])
    identity=case.get('pipeline_metadata',{}).get('document_membership_enrichment',{})
    available=(bool(retrieved['gold_document_ids']) and identity.get('reference_passages_verified') is True
        and retrieved['membership_upper_bound_complete'] and selected['membership_upper_bound_complete'])
    coherent=sl<=ru and tl<=su
    lower=len(rl-su)/len(ru) if available and coherent and ru else None
    upper=min(1.0,len(ru-sl)/len(rl)) if available and coherent and rl else (1.0 if available and ru else None)
    e7=(True if lower is not None and rl and lower>=.5 else
        False if upper is not None and rl and upper<.5 else None)
    ordered='unordered' not in str(case.get('trace_status',{}).get('generation_context','')).lower()
    five=isinstance(case.get('generation_context'),list) and len(case['generation_context'])==5
    top_low,top_high=tl&rl,tu&ru
    e8=(True if len(top_high)<2 else False if len(top_low)>=2 else None) if available and coherent and ordered and five else None
    exact=available and rl==ru and sl==su
    return {'status':'observed' if available and coherent else 'unknown', 'policy':POLICY,
        'retrieved_gold_document_ids':sorted(rl),'possibly_retrieved_gold_document_ids':sorted(ru),
        'retained_gold_document_ids':sorted(rl&sl), 'possibly_retained_gold_document_ids':sorted(ru&su),
        'lost_gold_document_ids':sorted(rl-su), 'possibly_lost_gold_document_ids':sorted(ru-sl),
        'lost_fraction':len(rl-sl)/len(rl) if exact and rl else None,
        'lost_fraction_bounds':[lower,upper] if lower is not None else None,
        'top_k':3,'required_top_k_gold_documents':2,
        'top_k_gold_document_ids':sorted(top_low),'possibly_top_k_gold_document_ids':sorted(top_high),
        'e7_failure':e7,'e8_failure':e8,'reference_chunk_observations':chunk_observations(case)}

def chunk_observations(case):
    refs={str(p['chunk_id']) for p in case.get('reference_passages') or [] if isinstance(p,dict) and p.get('chunk_id')}
    retrieved={str(p['chunk_id']) for p in case.get('retrieved_candidates') or [] if isinstance(p,dict) and p.get('chunk_id')}
    selected={str(p['chunk_id']) for p in case.get('generation_context') or [] if isinstance(p,dict) and p.get('chunk_id')}
    present=refs&retrieved;kept=present&selected
    return {'policy':'exact_reference_chunk_identity_observation_only',
        'retrieved_reference_chunk_ids':sorted(present),'retained_reference_chunk_ids':sorted(kept),
        'lost_reference_chunk_ids':sorted(present-selected),
        'loss_fraction':len(present-selected)/len(present) if present else None,
        'assigns_failure_label':False,
        'limitation':'Chunk identity is not semantic support; equivalent passages and annotation granularity require separate review.'}
