"""Chunking anchor rule (E1): answer chunks that lost the name the question uses to find them.

Fixed-size chunking can leave a fact in a chunk that no longer names its entity. In a hospital record, for
example, only the first chunk says "Name: Y. Evans"; the chunks with the physical-examination findings say
"Temperature: 98.6°F ..." with no name, so retrieval cannot tell them from other patients' records.

The rule, per gold document:
  anchors   = parts of the document title that appear in the question ("Parker General Hospital",
              "Y. Evans") plus the surnames of people the question names ("X. Name" -> "Name").
  needed    = indexed chunks of that document that hold a gold supporting excerpt.
  missed    = needed chunks absent from the complete initial retrieval.
  E1 fires when some needed chunk was missed, EVERY missed chunk lacks all anchors, and another chunk of the
  same document does contain an anchor (the link existed before chunking split it away).
The finding cites the anchor-less answer chunk, the chunk that holds the anchor and the source document, all
as exact substrings, so it passes the normal chunking evidence validation.

Inputs are classifier inputs only (question, source documents with titles, indexed chunks with their
gold-excerpt flags, retrieved candidates). No human failure label is read. E2 and E3 are not assessed by this
rule and are reported unknown. Default off; enabled by StagedFailureClassifier(chunking_anchor_rule=True).
"""
import re

POLICY = 'chunking_anchor_rule_v1'
NOT_ASSESSED = f'Not assessed: chunking uses the deterministic anchor rule ({POLICY}), which checks E1 only.'
WINDOW = 120


def _norm(text):
    return re.sub(r'[\s,]+', ' ', str(text or '').lower()).strip()


def question_anchors(question, title):
    """Title parts found in the question, then surnames of 'X. Name' people in the question."""
    anchors = [part for part in str(title or '').split('_') if part.strip() and _norm(part) in _norm(question)]
    anchors += [name.split('. ', 1)[1] for name in re.findall(r'\b[A-Z]\. [A-Z][a-z]+', str(question or ''))]
    return list(dict.fromkeys(anchors))


def _has_anchor(text, anchors):
    return any(_norm(anchor) in _norm(text) for anchor in anchors)


def _anchor_quote(text, anchors):
    """An exact substring of text around the first anchor found (case-insensitive search)."""
    low = text.lower()
    for anchor in anchors:
        for variant in (anchor, anchor.replace(', ', ' ').replace(',', '')):
            i = low.find(variant.lower())
            if i >= 0:
                return text[max(0, i - WINDOW // 2): i + len(variant) + WINDOW // 2].strip()
    return None


def _needed_chunks(case, doc_id):
    chunks = [c for c in case.get('indexed_chunks') or [] if isinstance(c, dict) and str(c.get('doc_id')) == doc_id]
    if any('contains_gold_supporting_excerpt' in c for c in chunks):
        return [c for c in chunks if c.get('contains_gold_supporting_excerpt')], chunks
    located = set()
    for match in case.get('gold_supporting_excerpt_matches') or []:
        for dm in match.get('document_matches') or []:
            if str(dm.get('doc_id')) == doc_id:
                for occ in dm.get('occurrences') or []:
                    located |= {str(cid) for cid in occ.get('chunk_ids') or []}
    return [c for c in chunks if str(c.get('chunk_id')) in located], chunks


def assess_chunking_anchor(case):
    """Return a chunking stage record ({'checks', 'validation_errors', ...}) without any model request."""
    question = case.get('original_question') or ''
    docs = [d for d in case.get('source_documents') or [] if isinstance(d, dict)]
    retrieved = {str(c.get('chunk_id')) for c in case.get('retrieved_candidates') or [] if isinstance(c, dict)}
    documents, evidence, reasons, assessable = [], [], [], False
    for doc in docs:
        doc_id = str(doc.get('doc_id'))
        anchors = question_anchors(question, doc.get('doc_title'))
        needed, chunks = _needed_chunks(case, doc_id)
        if not anchors or not needed:
            documents.append(dict(doc_id=doc_id, anchors=anchors, status='not_assessable',
                                  reason='No question anchor in the title or no answer chunk located.'))
            continue
        assessable = True
        missed = [c for c in needed if str(c.get('chunk_id')) not in retrieved]
        lost = [c for c in missed if not _has_anchor(c.get('text', ''), anchors)]
        holder = next((c for c in chunks if _has_anchor(c.get('text', ''), anchors)), None)
        fires = bool(missed) and len(lost) == len(missed) and holder is not None
        record = dict(doc_id=doc_id, anchors=anchors, needed=[c['chunk_id'] for c in needed],
                      missed=[c['chunk_id'] for c in missed], anchor_lost=[c['chunk_id'] for c in lost],
                      anchor_chunk=holder['chunk_id'] if holder else None, status='failure' if fires else 'pass')
        documents.append(record)
        if not fires:
            continue
        source_quote = _anchor_quote(doc.get('text', ''), anchors)
        holder_quote = _anchor_quote(holder.get('text', ''), anchors)
        if not source_quote or not holder_quote:
            record.update(status='not_assessable', reason='Anchor text could not be quoted exactly.')
            continue
        for c in lost:
            evidence.append({'source': 'indexed_chunks', 'item_id': str(c['chunk_id']), 'quote': c['text'][:300].strip(),
                             'observation': f'Answer-holding chunk {c["chunk_id"]} does not contain {", ".join(anchors)}; '
                                            'it was not in initial retrieval.'})
        evidence.append({'source': 'indexed_chunks', 'item_id': str(holder['chunk_id']), 'quote': holder_quote,
                         'observation': f'Only chunk {holder["chunk_id"]} of document {doc_id} carries the anchor.'})
        evidence.append({'source': 'source_documents', 'item_id': doc_id, 'quote': source_quote,
                         'observation': f'The source document ties the anchor to the record whose facts were split away.'})
        reasons.append(f'Document {doc_id}: the answer chunks {", ".join(record["anchor_lost"])} hold the needed facts but '
                       f'never name {" / ".join(anchors)}; only {holder["chunk_id"]} does. Retrieval missed every one of '
                       'them, because chunking cut the entity the question asks about away from its facts.')
    if evidence:
        e1 = {'status': 'defect', 'reason': ' '.join(reasons), 'evidence': evidence}
    elif assessable:
        e1 = {'status': 'no_defect', 'evidence': [],
              'reason': 'Every answer chunk that retrieval missed still names the question\'s entity, or none was missed.'}
    else:
        e1 = {'status': 'unknown', 'evidence': [], 'reason': 'No gold document had both a question anchor and a located answer chunk.'}
    return {'policy': POLICY, 'checks': {'E1': e1,
            'E2': {'status': 'unknown', 'reason': NOT_ASSESSED, 'evidence': []},
            'E3': {'status': 'unknown', 'reason': NOT_ASSESSED, 'evidence': []}},
            'validation_errors': [], 'documents': documents}
