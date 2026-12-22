"""Pair probes version 4 (add mode): find failures ours_v2 did not list. The main label never changes.

One "points" call compares the reference answer's asked-for points with the original answer and the original top 8:
  E4   point missed or wrong, stated in none of the original top 8; a focused search with the RAG's own retriever
       returns a new passage that the judge confirms states the point  -> evidence existed but retrieval missed it
  E12  point missed, stated in a passage of the generator's top 5; asked alone on the same 5 passages, the generator
       states it correctly (judge)                                    -> usable evidence left out
  E13  point stated wrongly, stated correctly in a passage of the top 5; asked alone on the same 5 passages, the
       generator states it correctly (judge)                          -> supplied evidence misread or misapplied
  E9   the reference says the question (or a part) cannot be answered, but the answer gives content  (rule, no probe)
A point stated in the top 8 but not in the top 5 is lost at reranking (E7/E8 territory, ours_v2's own rules): no test.
Labels ours_v2 already lists are not tested. At most MAX_PROBES follow-ups per case.

Services: llm(stage, system, user, schema) -> dict; rag.retrieve_records(question, k) -> [{chunk_id, text}];
rag.answer_with_context(question, passages) -> str.
"""
import re

from . import prompts
from .signals import assert_label_free

VERSION = 'pair_probe_v4'
RETRIEVE_K = 8
MAX_PROBES = 3
MAX_NEW_PASSAGES = 3     # new passages per E4 search shown to the judge (by retrieval rank)
ASKS_TIME = re.compile(r'\b(when|year|years|month|date|dates|time|times|earlier|earliest|later|latest|first|last|'
                       r'before|after|sequence|timeline|order|how long)\b', re.IGNORECASE)


def usable_points(case, reply):
    """Asked-for points; a date-only point counts only when the question asks about time (v3 lesson, case 2307)."""
    asks_time = bool(ASKS_TIME.search(case['original_question']))
    kept, dropped = [], []
    for point in reply.get('points', []):
        (dropped if point.get('date_only') and not asks_time else kept).append(point)
    return kept, dropped


def plan_tests(case, points, listed):
    top8 = [c['chunk_id'] for c in case.get('retrieved_candidates') or []]
    top5 = {c['chunk_id'] for c in case.get('generation_context') or []}
    plans = []
    for i, p in enumerate(points):
        status, where, question = p.get('answer_status'), p.get('passage_chunk_id', ''), p.get('question', '').strip()
        if status == 'covered' or not question:
            continue
        if where not in top8:            # stated in none of the original top 8 (an unknown id counts as none)
            label = 'E4'
        elif where in top5:
            label = 'E12' if status == 'missing' else 'E13'
        else:
            continue                      # in top 8, not in top 5: lost at reranking; not tested here
        if label not in listed:
            plans.append(dict(point_index=i, label=label, point=p['point'], question=question, passage_chunk_id=where))
    return plans[:MAX_PROBES]


def run_case(case, main, labels, llm, rag):
    assert_label_free(case)
    listed = list(labels or [])
    record = dict(version=VERSION, ours_v2_main=main, ours_v2_labels=listed, final=main)
    reply = llm('points', prompts.POINTS_SYSTEM, prompts.points_user(case), prompts.POINTS_SCHEMA)
    points, dropped = usable_points(case, reply)
    record.update(points_reply=reply, dropped_date_only=[p['point'] for p in dropped])

    added, reasons = [], {}
    if ('E9' not in listed and reply.get('reference_says_unanswerable') is True
            and reply.get('answer_gives_content_for_unanswerable') is True):
        added.append('E9')
        reasons['E9'] = 'reference says (part of) the question cannot be answered, but the answer gives content'

    plans = plan_tests(case, points, listed)
    top8 = {c['chunk_id'] for c in case.get('retrieved_candidates') or []}
    context = [dict(chunk_id=c['chunk_id'], text=c['text']) for c in case.get('generation_context') or []]
    items = []                            # what the judge sees, each linked to its plan
    for n, plan in enumerate(plans):
        if plan['label'] == 'E4':
            records = rag.retrieve_records(plan['question'], RETRIEVE_K)
            plan['retrieved'] = [r['chunk_id'] for r in records]
            new = [r for r in records if r['chunk_id'] not in top8][:MAX_NEW_PASSAGES]
            plan['new_passages'] = [r['chunk_id'] for r in new]
            for r in new:
                items.append((n, r['chunk_id'], dict(kind='passage', point=plan['point'], text=r['text'])))
        else:
            plan['answer'] = rag.answer_with_context(plan['question'], context)
            items.append((n, None, dict(kind='answer', point=plan['point'], question=plan['question'], text=plan['answer'])))
    if items:
        judged = llm('judge', prompts.JUDGE_V4_SYSTEM, prompts.judge_v4_user(case, [i[2] for i in items]),
                     prompts.JUDGE_V4_SCHEMA)
        verdicts = {v['index']: v['verdict'] for v in judged.get('verdicts', [])
                    if isinstance(v.get('index'), int) and 0 <= v['index'] < len(items)}
        for k, (n, chunk, _) in enumerate(items):
            plans[n].setdefault('verdicts', []).append(dict(chunk_id=chunk, verdict=verdicts.get(k, 'missing_verdict')))
    for plan in plans:
        plan['supported'] = any(v['verdict'] == 'yes' for v in plan.get('verdicts', []))
        if plan['supported'] and plan['label'] not in added:
            added.append(plan['label'])
            reasons[plan['label']] = {
                'E4': 'a focused search finds a new passage stating a point absent from the original top 8',
                'E12': 'a missed point is in the top 5 and the generator states it when asked alone',
                'E13': 'a wrongly stated point is in the top 5 and the generator states it correctly when asked alone',
            }[plan['label']]
    record.update(tests=plans, test='+'.join(p['label'] for p in plans) or ('E9' if 'E9' in added else None),
                  labels=listed + added, added=added, reasons=reasons,
                  decision=('add ' + ', '.join(added)) if added else 'nothing added')
    return record
