"""B2-H -> U1 B0+B2 package pieces, used by the shared converter b2_label_pair_probe/to_b2_package.py (build_package).
The question purpose comes from the RAG action + question family, never from a label; label probabilities are not
passed on. Claim-source links of the original answer become review findings.
"""

PURPOSE = {('search', 'CHUNK_INTEGRITY'): 'controlled_reformulation', ('generator_top5', 'CLAIM_SOURCING'): 'evidence_verification',
           ('generator_top5', 'TEMPORAL_CHECK'): 'evidence_verification', ('generator_top5', 'NUMERIC_CHECK'): 'evidence_verification'}


def tests(decision):
    """B2-H rounds in the converter's shared test shape, plus the texts of the new passages that were judged."""
    out, texts = [], {}
    for r in decision.get('rounds', []):
        obs = r['observation']
        texts.update({p['chunk_id']: p['text'] for p in obs.get('new_passages', [])})
        way = 'search' if r['action'] == 'search' else 'top5'
        purpose = PURPOSE.get((r['action'], r['family']), 'direct_retrieval' if way == 'search' else 'answer_coverage')
        out.append(dict(part=r['target'], question=r['question'], way=way, purpose=purpose,
                        retrieved=obs.get('retrieved', []), new_passages=[p['chunk_id'] for p in obs.get('new_passages', [])],
                        answer=obs.get('answer'), verdicts=r['verdicts'], opposite=None))
    return out, texts


def claim_findings(decision):
    return [dict(subquestion_id=None, claim_of_original_answer=c.get('claim', ''),
                 source_chunk_id=c.get('source_chunk_id') or None, source_quote=c.get('source_quote', ''),
                 quote_verified=bool(c.get('quote_verified')),
                 reviewer='B2-H claim-source link (gold-free; model output, quote checked by code)')
            for c in decision.get('hypotheses', {}).get('claims', [])]
