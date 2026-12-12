"""Canonical evaluator reference records, kept separate from generator input."""
import copy

def reference_catalog(case):
    identity=case.get('pipeline_metadata',{}).get('document_membership_enrichment',{})
    if identity.get('reference_passages_verified') is not True:return {}
    result={}
    for i,item in enumerate(case.get('reference_passages') or [],1):
        if not isinstance(item,dict) or not item.get('chunk_id') or not item.get('text'):continue
        result[f'reference_{i}']={'source':'reference_passages','item_id':str(item['chunk_id']),
            'quote':item['text'],'observation':'Corpus-verified evaluator reference excerpt; not proof of original generator input.'}
    return result

def resolve_reference_id(citation,case):
    """Resolve a doc-ID alias only when its exact quote selects one real passage.

    Do not alter quotes, guess a source, choose between duplicate matches, or
    promote evaluator material into generator evidence.
    """
    if not isinstance(citation,dict) or citation.get('source')!='reference_passages':return citation,None
    identity=case.get('pipeline_metadata',{}).get('document_membership_enrichment',{})
    if identity.get('reference_passages_verified') is not True:return citation,None
    items=case.get('reference_passages') or [];given=citation.get('item_id');quote=citation.get('quote')
    if any(isinstance(p,dict) and str(p.get('chunk_id'))==given for p in items):return citation,None
    if not isinstance(given,str) or not isinstance(quote,str) or not quote.strip():return citation,None
    matches=[p for p in items if isinstance(p,dict) and str(p.get('doc_id'))==given
        and isinstance(p.get('text'),str) and quote in p['text'] and p.get('chunk_id')]
    if len(matches)!=1:return citation,None
    result=copy.deepcopy(citation);result['item_id']=str(matches[0]['chunk_id'])
    return result,{'source':'reference_passages','old_item_id':given,'item_id':result['item_id'],
        'policy':'unique_exact_quote_in_verified_reference_document'}
