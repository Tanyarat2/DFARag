"""Pair probes version 6: GOLD-FREE dynamic follow-up questions (add mode). The main label never changes.

Same inputs as v5 (trace_view: question, original answer, original top 8 and which of them the generator saw, plus
the RAG's answers to the follow-ups). Never the gold answer, gold excerpts, source documents or labels.
Changes from v5 (after checking v5 by hand on the tuning cases):
  - E9 removed: deciding that a question is unanswerable needs the gold answer, which this method may not see.
  - A judge "yes" counts only with evidence: the information plus a verbatim quote from the text it judged (and, for
    a follow-up answer, also from the passage it must agree with). A missing or non-verbatim quote counts as "no".
Tests: E4 (no top-8 passage gives a requested part; a focused search finds one that does), E12 (the answer omits a
part that a top-5 passage gives; asked alone on the same 5 passages the generator gives it), E13 (the answer
contradicts a top-5 passage on a part; asked alone it gives the passage's version).
"""
import re

from . import prompts_v6 as P
from .method_v5 import ALLOWED_CASE_FIELDS, MAX_NEW_PASSAGES, MAX_PROBES, RETRIEVE_K, trace_view  # noqa: F401

VERSION = 'pair_probe_v6_goldfree'
REASONS = {'E4': 'no original passage gives a requested part; a focused search finds one that does (quoted)',
           'E12': 'the answer omits a part a generator passage gives; asked alone, the generator gives it (quoted)',
           'E13': 'the answer contradicts a generator passage; asked alone, the generator gives the passage version (quoted)'}


def _norm(text):
    return ' '.join((text or '').replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').split()).lower()


def quoted(quote, text):
    """A quote counts if it is non-trivial and appears verbatim (up to whitespace, case and curly quotes)."""
    q = _norm(quote).strip(' .')
    return len(q) >= 8 and q in _norm(text)


def plan_tests(view, parts, listed):
    top8 = {p['chunk_id'] for p in view['top8']}
    top5 = {p['chunk_id'] for p in view['top5']}
    plans = []
    for i, part in enumerate(parts):
        status, where, question = part.get('answer_status'), part.get('support_chunk_id', ''), part.get('question', '').strip()
        if not question:
            continue
        if where not in top8:
            label = 'E4'
        elif where in top5 and status in ('not_addressed', 'declined'):
            label = 'E12'
        elif where in top5 and status == 'addressed' and part.get('conflict') is True:
            label = 'E13'
        else:
            continue
        if label not in listed:
            plans.append(dict(part_index=i, label=label, part=part['part'], answer_status=status, question=question,
                              support_chunk_id=where if where in top8 else ''))
    return plans[:MAX_PROBES]


def run_case(case, main, labels, llm, rag):
    view = trace_view(case)
    listed = list(labels or [])
    record = dict(version=VERSION, inputs=list(ALLOWED_CASE_FIELDS), ours_v2_main=main, ours_v2_labels=listed, final=main)
    reply = llm('plan', P.PLAN_SYSTEM, P.plan_user(view), P.PLAN_SCHEMA)
    record['plan_reply'] = reply
    plans = plan_tests(view, reply.get('parts', []), listed)
    top8 = {p['chunk_id'] for p in view['top8']}
    texts = {p['chunk_id']: p['text'] for p in view['top8']}
    items = []                       # (plan index, chunk id, item for the judge, text the quote must come from, passage)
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
