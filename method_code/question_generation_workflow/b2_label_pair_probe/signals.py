"""Facts read from one classifier input (no model call): where the reference excerpts are in the original trace.

Uses `gold_supporting_excerpt_matches`, which the case input already carries (reference evidence, not failure labels):
  located      the excerpt was found in the indexed chunks of a source document
  retrieved    the original top-8 retrieval fully covers the excerpt
  in_context   the original top-5 generator context fully covers the excerpt
  chunk_ids    chunks that hold (part of) the excerpt
"""

LABEL_FIELDS = ('error_category', 'error_stage', 'human_label', 'gold_label')


def excerpts(case):
    rows = []
    for item in case.get('gold_supporting_excerpt_matches') or []:
        if item.get('status') != 'located':
            continue
        chunks, whole = [], []
        for match in item.get('document_matches') or []:
            for occurrence in match.get('occurrences') or []:
                chunks += [c for c in occurrence.get('chunk_ids') or [] if c not in chunks]
                whole += [c for c in occurrence.get('full_excerpt_chunk_ids') or [] if c not in whole]
        rows.append(dict(id=item.get('excerpt_id'), text=item.get('text', ''), chunk_ids=chunks, whole_chunk_ids=whole,
                         retrieved=bool(item.get('retrieved_coverage_complete')),
                         in_context=bool(item.get('reranked_coverage_complete'))))
    return rows


def case_signals(case):
    rows = excerpts(case)
    missed = [r for r in rows if not r['retrieved']]
    return dict(excerpts=len(rows), retrieved=sum(r['retrieved'] for r in rows),
                in_context=sum(r['in_context'] for r in rows),
                missed_by_retrieval=missed,
                all_in_context=bool(rows) and all(r['in_context'] for r in rows))


def assert_label_free(value):
    """The method never sees human failure labels."""
    import json
    text = json.dumps(value, ensure_ascii=False)
    for field in LABEL_FIELDS:
        if f'"{field}"' in text:
            raise ValueError(f'human label field {field} found in method input')
