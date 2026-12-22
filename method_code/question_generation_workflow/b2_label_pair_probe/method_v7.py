"""Pair probes version 7: GOLD-FREE dynamic follow-up questions (add mode). The main label never changes.

Same inputs and tests as v6 (E4, E12, E13; judge "yes" needs verbatim quotes; no E9). Changes from v6, after checking
v6 by hand on the tuning cases:
  - plan prompt v7: parts are the specific information asked for; "addressed" and "support" need that information.
  - the plan step runs twice (PLAN_RUNS) and the tests of both runs are merged (unique by label and part), because a
    single run varied between runs and missed real cases.
"""
from . import prompts_v7 as P
from .method_v5 import ALLOWED_CASE_FIELDS, MAX_NEW_PASSAGES, RETRIEVE_K, trace_view  # noqa: F401
from .method_v6 import REASONS, _norm, plan_tests, quoted

VERSION = 'pair_probe_v7_goldfree'
PLAN_RUNS = 2
MAX_PROBES = 4


def merged_plans(view, replies, listed):
    plans, seen = [], set()
    for run, reply in enumerate(replies):
        for plan in plan_tests(view, reply.get('parts', []), listed):
            key = (plan['label'], _norm(plan['part']))
            if key not in seen:
                seen.add(key)
                plans.append(dict(plan, plan_run=run))
    return plans[:MAX_PROBES]


def run_case(case, main, labels, llm, rag):
    view = trace_view(case)
    listed = list(labels or [])
    record = dict(version=VERSION, inputs=list(ALLOWED_CASE_FIELDS), ours_v2_main=main, ours_v2_labels=listed, final=main)
    replies = [llm('plan' if r == 0 else f'plan_{r + 1}', P.PLAN_SYSTEM, P.plan_user(view), P.PLAN_SCHEMA)
               for r in range(PLAN_RUNS)]
    record['plan_replies'] = replies
    plans = merged_plans(view, replies, listed)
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
                items.append((n, r['chunk_id'], dict(kind='passage', part=plan['part'], text=r['text']), r['text'], None))
        else:
            plan['answer'] = rag.answer_with_context(plan['question'], view['top5'])
            passage = texts[plan['support_chunk_id']]
            items.append((n, None, dict(kind='answer', part=plan['part'], text=plan['answer'], passage=passage),
                          plan['answer'], passage))
    if items:
        judged = llm('judge', P.JUDGE_SYSTEM, P.judge_user(view, [i[2] for i in items]), P.JUDGE_SCHEMA)
        by_index = {v['index']: v for v in judged.get('verdicts', [])
                    if isinstance(v.get('index'), int) and 0 <= v['index'] < len(items)}
        for k, (n, chunk, _, text, passage) in enumerate(items):
            v = by_index.get(k, {})
            ok = v.get('verdict') == 'yes' and bool(v.get('information', '').strip()) and quoted(v.get('text_quote'), text) \
                and (passage is None or quoted(v.get('passage_quote'), passage))
            plans[n].setdefault('verdicts', []).append(dict(
                chunk_id=chunk, verdict=v.get('verdict', 'missing_verdict'), accepted=ok,
                information=v.get('information', ''), text_quote=v.get('text_quote', ''),
                passage_quote=v.get('passage_quote', ''),
                rejected_reason=None if ok or v.get('verdict') != 'yes' else 'quote not found verbatim'))
    added, reasons = [], {}
    for plan in plans:
        plan['supported'] = any(v['accepted'] for v in plan.get('verdicts', []))
        if plan['supported'] and plan['label'] not in added:
            added.append(plan['label'])
            reasons[plan['label']] = REASONS[plan['label']]
    record.update(tests=plans, test='+'.join(p['label'] for p in plans) or None, labels=listed + added,
                  added=added, reasons=reasons, decision=('add ' + ', '.join(added)) if added else 'nothing added')
    return record
