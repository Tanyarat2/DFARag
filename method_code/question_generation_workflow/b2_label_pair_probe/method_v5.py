"""Pair probes version 5: GOLD-FREE dynamic follow-up questions (add mode). The main label never changes.

Inputs (whitelisted by trace_view): the question, the original answer, the original top 8 passages and which of them
the generator saw (top 5) -- the same trace a static method (B1) gets -- plus the RAG's answers to the follow-ups.
The gold answer, gold excerpts, source documents and human labels are never read (see qg-must-be-gold-free).

One plan call splits the QUESTION into requested parts and locates each in the original top 8. Code then tests:
  E4   no top-8 passage gives the part; a focused search returns a new passage that the judge says gives it
  E12  the answer gives nothing for the part (or declines), but a top-5 passage gives it; asked alone on the same 5
       passages, the generator gives it (judge, against that passage)
  E13  the answer's content for the part contradicts a top-5 passage that gives it; asked alone on the same 5
       passages, the generator gives the passage's version (judge)
  E9   the answer gives content for a part that no top-8 passage gives AND the focused search finds none either:
       the system answered where it had no support (it should have declined). Approximation: a search is not proof
       of absence from the corpus.
A part given only by a passage in the top 8 but not the top 5 is lost at reranking (ours_v2's E7/E8 rules): no test.
"""
from . import prompts_v5 as P

VERSION = 'pair_probe_v5_goldfree'
RETRIEVE_K = 8
MAX_PROBES = 3
MAX_NEW_PASSAGES = 3
ALLOWED_CASE_FIELDS = ('original_question', 'original_rag_answer', 'retrieved_candidates', 'generation_context')


def trace_view(case):
    """The only case data the method uses. Nothing else (gold answer, excerpts, sources, labels) is copied."""
    top5 = [c['chunk_id'] for c in case.get('generation_context') or []]
    texts5 = {c['chunk_id']: c['text'] for c in case.get('generation_context') or []}
    return dict(question=case['original_question'], answer=case['original_rag_answer'],
                top8=[dict(chunk_id=c['chunk_id'], text=c['text'], generator_saw=c['chunk_id'] in top5)
                      for c in case.get('retrieved_candidates') or []],
                top5=[dict(chunk_id=k, text=texts5[k]) for k in top5])


def plan_tests(view, parts, listed):
    top8 = {p['chunk_id']: p for p in view['top8']}
    top5 = {p['chunk_id'] for p in view['top5']}
    plans = []
    for i, part in enumerate(parts):
        status, where, question = part.get('answer_status'), part.get('support_chunk_id', ''), part.get('question', '').strip()
        if not question:
            continue
        if where not in top8:                       # no original passage gives this part (unknown id counts as none)
            label = 'E4'
        elif where in top5 and status in ('not_addressed', 'declined'):
            label = 'E12'
        elif where in top5 and status == 'addressed' and part.get('conflict') is True:
            label = 'E13'
        else:
            continue                                 # answered consistently, or only in top 8 (reranking): no test
        plans.append(dict(part_index=i, label=label, part=part['part'], answer_status=status, question=question,
                          support_chunk_id=where if where in top8 else ''))
    # E4 searches also serve the E9 check, so they run even when E4 is already listed; E12/E13 only when not listed.
    plans = [p for p in plans if p['label'] == 'E4' or p['label'] not in listed]
    return plans[:MAX_PROBES]


def run_case(case, main, labels, llm, rag):
    view = trace_view(case)
    listed = list(labels or [])
    record = dict(version=VERSION, inputs=list(ALLOWED_CASE_FIELDS), ours_v2_main=main, ours_v2_labels=listed, final=main)
    reply = llm('plan', P.PLAN_SYSTEM, P.plan_user(view), P.PLAN_SCHEMA)
    parts = reply.get('parts', [])
    record['plan_reply'] = reply
    plans = plan_tests(view, parts, listed)
    top8 = {p['chunk_id'] for p in view['top8']}
    texts = {p['chunk_id']: p['text'] for p in view['top8']}
    items = []
    for n, plan in enumerate(plans):
        if plan['label'] == 'E4':
            records = rag.retrieve_records(plan['question'], RETRIEVE_K)
            plan['retrieved'] = [r['chunk_id'] for r in records]
            new = [r for r in records if r['chunk_id'] not in top8][:MAX_NEW_PASSAGES]
            plan['new_passages'] = [r['chunk_id'] for r in new]
            for r in new:
                items.append((n, r['chunk_id'], dict(kind='passage', part=plan['part'], text=r['text'])))
        else:
            plan['answer'] = rag.answer_with_context(plan['question'], view['top5'])
            items.append((n, None, dict(kind='answer', part=plan['part'], text=plan['answer'],
                                        passage=texts[plan['support_chunk_id']])))
    if items:
        judged = llm('judge', P.JUDGE_SYSTEM, P.judge_user(view, [i[2] for i in items]), P.JUDGE_SCHEMA)
        verdicts = {v['index']: v['verdict'] for v in judged.get('verdicts', [])
                    if isinstance(v.get('index'), int) and 0 <= v['index'] < len(items)}
        for k, (n, chunk, _) in enumerate(items):
            plans[n].setdefault('verdicts', []).append(dict(chunk_id=chunk, verdict=verdicts.get(k, 'missing_verdict')))

    added, reasons = [], {}
    for plan in plans:
        plan['supported'] = any(v['verdict'] == 'yes' for v in plan.get('verdicts', []))
        label = plan['label']
        if label == 'E4' and not plan['supported'] and plan['answer_status'] == 'addressed':
            label, plan['e9_candidate'] = 'E9', True   # answered with no support before or after a focused search
            plan['supported'] = all(v['verdict'] == 'no' for v in plan.get('verdicts', []))
        if plan['supported'] and label not in listed and label not in added:
            added.append(label)
            reasons[label] = {
                'E4': 'no original passage gives a requested part; a focused search finds one that does',
                'E12': 'a requested part is in the generator passages, the answer omits it, the generator gives it when asked alone',
                'E13': 'the answer contradicts a generator passage; asked alone, the generator gives the passage version',
                'E9': 'the answer gives content for a part that no passage gives, even after a focused search',
            }[label]
    record.update(tests=plans, test='+'.join(p['label'] for p in plans) or None, labels=listed + added,
                  added=added, reasons=reasons, decision=('add ' + ', '.join(added)) if added else 'nothing added')
    return record
