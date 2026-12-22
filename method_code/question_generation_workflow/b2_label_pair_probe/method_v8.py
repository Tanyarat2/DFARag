"""Pair probes version 8: GOLD-FREE dynamic follow-up questions. Its output becomes B0+B2 classifier evidence
(to_b2_package.py); the label it would add is kept only as a development measure (add mode).

Inputs: trace_view only (question, original answer, original top 8 and which 5 the generator saw) plus the RAG's
answers to the follow-ups. Never gold, source documents or labels. Not ours_v2's labels either: B2 must not depend on
the B0 classifier's output.

Changes from v7 (2026-12-04, after checking v7 by hand):
  1. Both ways. Every probed part is asked twice: a fresh search (does retrieval find it?) and the generator over
     the original top 5 (can the generator give it?). The outcome pattern decides, not the plan's guess:
       search finds it, generator does not                       -> E4  (retrieval missed it)
       generator gives it (search or not)                        -> E12 (evidence was there; answer omitted it), or
                                                                    E13 if the original answer stated a conflicting
                                                                    version of this part
       neither                                                   -> nothing
  2. Ranking (at most MAX_PARTS parts, 2 probes each = the team's limit of 6): parts both plan runs produce first;
     then parts whose names and years do not already appear in the top 8 (the plan may have missed a passage);
     date-only parts last.
  3. Opposite checks (one extra call, only for found information): E4 is dropped if the original top 8 already
     states it; E12 is dropped if the original answer already states it.
  4. Anchor check (code): the years and names of the part must appear in the text that is said to give it.
  5. When unsure, add nothing: an unverified quote counts as no for a finding and as yes for an opposite check.

Fixes after the paid tuning run tuning50_v8_goldfree_r1 (2026-12-05; bugs, not method changes):
  a. Anchor check over the whole document: Dragon Ball chunks are 128 tokens, so a passage often states the value
     while the year or company name sits in another chunk of the same document (3383: "$20 million" in 57_4,
     "2019" in 57_0/57_6). A search passage is now anchored against itself plus every other chunk of the same
     document that the RAG returned (the follow-up search or the original top 8). Chunk ids are "<doc>_<n>".
  b. Answer quote: the judge sometimes copies the passage sentence as text_quote for an answer (3560). An answer is
     still accepted if the stated information itself appears in the answer and the passage quote is verified in the
     named top-5 passage.
  c. Possessive names: "MediaCorp's" is anchored as "MediaCorp".
  Fix a applies to both ways (for the generator way: the named top-5 passage plus the other original top-8 chunks of
  its document).
"""
import re

from . import prompts_v8 as P
from .method_v5 import ALLOWED_CASE_FIELDS, MAX_NEW_PASSAGES, RETRIEVE_K, trace_view  # noqa: F401
from .method_v6 import _norm, quoted

VERSION = 'pair_probe_v8_1_goldfree'   # v8 + fixes a/b (2026-12-05)
PLAN_RUNS = 2
MAX_PARTS = 3          # x2 ways = 6 follow-up questions (shared team limit)
YEAR = re.compile(r'\b(?:19|20)\d\d\b')
NAME = re.compile(r"\b[A-Z][\w&.'-]*(?:\s+(?:[A-Z][\w&.'-]*|of|and|&))*")
NOT_NAMES = {'What', 'When', 'Which', 'Who', 'How', 'Why', 'The', 'A', 'An', 'In', 'On', 'Of', 'Value', 'Date',
             'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
             'November', 'December'}
DATE_WORDS = re.compile(r'\b(date|time|when|year|month|day)\b', re.I)


def anchors(part):
    """Years and proper names the requested information is about (a cheap identity check, not a meaning check)."""
    names = []
    for m in NAME.finditer(part):
        words = [w for w in m.group(0).split() if w not in NOT_NAMES]
        if words and words[0][0].isupper():
            name = re.sub(r"['’]s$", '', words[0]).strip(".'’")   # fix c: "MediaCorp's" -> "MediaCorp"
            names.append(name)                               # first significant word of the name
    return dict(years=sorted(set(YEAR.findall(part))), names=sorted(set(n for n in names if len(n) > 2)))


def anchored(part, text):
    a, t = anchors(part), _norm(text)
    return all(y in t for y in a['years']) and all(n.lower() in t for n in a['names'])


def doc_of(chunk_id):
    return str(chunk_id).rsplit('_', 1)[0]


def document_text(chunk_id, chunks):
    """The chunk plus every other chunk of the same document in `chunks` (chunk_id -> text), for the anchor check."""
    doc = doc_of(chunk_id)
    first = [chunks[chunk_id]] if chunk_id in chunks else []
    return ' '.join(first + [t for c, t in chunks.items() if c != chunk_id and doc_of(c) == doc])


def probe_parts(view, replies):
    """Parts that need a probe, merged over the plan runs, ranked, at most MAX_PARTS."""
    top8 = {p['chunk_id'] for p in view['top8']}
    top5 = {p['chunk_id'] for p in view['top5']}
    merged = {}
    for run, reply in enumerate(replies):
        for part in reply.get('parts', []):
            question = (part.get('question') or '').strip()
            if not question:
                continue
            where, status = part.get('support_chunk_id', ''), part.get('answer_status')
            in_top5, in_top8 = where in top5, where in top8
            answered_ok = status == 'addressed' and in_top8 and part.get('conflict') is not True
            if answered_ok or (in_top8 and not in_top5):   # answered consistently, or lost at reranking (E7/E8 rules)
                continue
            key = _norm(question)
            if key in merged:
                merged[key]['runs'].add(run)
                continue
            merged[key] = dict(part=part['part'], question=question, answer_status=status,
                               plan_conflict=bool(part.get('conflict')), support_chunk_id=where if in_top8 else '',
                               runs={run})
    top8_text = ' '.join(p['text'] for p in view['top8'])
    parts = list(merged.values())
    for p in parts:
        p['both_runs'] = len(p['runs']) == len(replies)
        p['anchors_in_top8'] = not p['support_chunk_id'] and anchored(p['part'], top8_text) and \
            bool(anchors(p['part'])['years'] or anchors(p['part'])['names'])
        p['date_only'] = bool(DATE_WORDS.search(p['part']))
        p['runs'] = sorted(p['runs'])
    parts.sort(key=lambda p: (not p['both_runs'], p['anchors_in_top8'], p['date_only']))   # stable: plan order kept
    for rank, p in enumerate(parts, 1):
        p['rank'] = rank
    return parts[:MAX_PARTS], parts[MAX_PARTS:]


def run_case(case, main=None, labels=None, llm=None, rag=None):
    view = trace_view(case)
    listed = list(labels or [])
    record = dict(version=VERSION, inputs=list(ALLOWED_CASE_FIELDS), ours_v2_main=main, ours_v2_labels=listed, final=main)
    replies = [llm('plan' if r == 0 else f'plan_{r + 1}', P.PLAN_SYSTEM, P.plan_user(view), P.PLAN_SCHEMA)
               for r in range(PLAN_RUNS)]
    record['plan_replies'] = replies
    parts, dropped = probe_parts(view, replies)
    record['parts_not_probed'] = [dict(part=p['part'], rank=p['rank']) for p in dropped]
    top8 = {p['chunk_id']: p['text'] for p in view['top8']}
    top5 = {p['chunk_id']: p['text'] for p in view['top5']}

    # 1. ask both ways
    items = []                                     # (part index, way, chunk id, item for judge, judged text)
    for n, part in enumerate(parts):
        records = rag.retrieve_records(part['question'], RETRIEVE_K)
        part['_seen'] = dict(top8, **{r['chunk_id']: r['text'] for r in records})   # for the document-level anchor check
        part['search'] = dict(retrieved=[r['chunk_id'] for r in records],
                              new_passages=[dict(chunk_id=r['chunk_id'], text=r['text'])
                                            for r in records if r['chunk_id'] not in top8][:MAX_NEW_PASSAGES])
        for r in part['search']['new_passages']:
            items.append((n, 'search', r['chunk_id'], dict(kind='passage', requested=part['part'], text=r['text']), r['text']))
        answer = rag.answer_with_context(part['question'], view['top5'])
        part['top5'] = dict(answer=answer)
        items.append((n, 'top5', None, dict(kind='answer', requested=part['part'], text=answer,
                                            passages=[dict(chunk_id=k, text=t) for k, t in top5.items()]), answer))

    # 2. judge (quotes checked by code, then the anchor check)
    for part in parts:
        part['search']['verdicts'], part['top5']['verdicts'] = [], []
    if items:
        judged = llm('judge', P.JUDGE_SYSTEM, P.judge_user(view, [i[3] for i in items]), P.JUDGE_SCHEMA)
        by_index = {v['index']: v for v in judged.get('verdicts', [])
                    if isinstance(v.get('index'), int) and 0 <= v['index'] < len(items)}
        for k, (n, way, chunk, _, text) in enumerate(items):
            v, part = by_index.get(k, {}), parts[n]
            reason = None
            if v.get('verdict') == 'yes':
                passage = top5.get(v.get('passage_chunk_id', '')) if way == 'top5' else text
                info = v.get('information', '').strip()
                passage_ok = way == 'top5' and bool(passage) and quoted(v.get('passage_quote'), passage)
                text_ok = quoted(v.get('text_quote'), text) or \
                    (passage_ok and len(_norm(info)) >= 2 and _norm(info) in _norm(text))   # fix b
                anchor_text = document_text(v.get('passage_chunk_id', ''), top8) if way == 'top5' \
                    else document_text(chunk, part['_seen'])                                     # fix a
                if not (info and text_ok):
                    reason = 'quote not found verbatim'
                elif way == 'top5' and not passage_ok:
                    reason = 'passage quote not found in the named top-5 passage'
                elif not anchored(part['part'], anchor_text):
                    reason = 'names or years of the requested part are not in the text'
            part[way]['verdicts'].append(dict(
                chunk_id=chunk, verdict=v.get('verdict', 'missing_verdict'), accepted=v.get('verdict') == 'yes' and reason is None,
                information=v.get('information', ''), text_quote=v.get('text_quote', ''),
                passage_chunk_id=v.get('passage_chunk_id', ''), passage_quote=v.get('passage_quote', ''),
                rejected_reason=reason))

    # 3. opposite checks, only for information that was found
    checks = []                                     # (part index, kind)
    check_items = []
    for n, part in enumerate(parts):
        for way in ('search', 'top5'):
            part[way]['found'] = any(v['accepted'] for v in part[way]['verdicts'])
        info = next((v['information'] for way in ('search', 'top5') for v in part[way]['verdicts'] if v['accepted']), '')
        if part['search']['found'] and not part['top5']['found']:
            checks.append((n, 'original_passages'))
            check_items.append(dict(kind='original_passages', requested=part['part'], information=info,
                                    passages=[dict(chunk_id=k, text=t) for k, t in top8.items()]))
        if part['top5']['found']:
            checks.append((n, 'original_answer'))
            check_items.append(dict(kind='original_answer', requested=part['part'], information=info, text=view['answer']))
    for part in parts:
        part['opposite'] = {}
    if check_items:
        checked = llm('check', P.CHECK_SYSTEM, P.check_user(view, check_items), P.CHECK_SCHEMA)
        by_index = {v['index']: v for v in checked.get('verdicts', []) if isinstance(v.get('index'), int)}
        for k, (n, kind) in enumerate(checks):
            v = by_index.get(k, {})
            source = top8.get(v.get('chunk_id', ''), ' '.join(top8.values())) if kind == 'original_passages' else view['answer']
            says_yes = v.get('verdict') == 'yes'
            verified = says_yes and quoted(v.get('quote'), source)
            parts[n]['opposite'][kind] = dict(verdict=v.get('verdict', 'missing_verdict'), quote=v.get('quote', ''),
                                              chunk_id=v.get('chunk_id', ''), already_stated=says_yes or not v,
                                              quote_verified=verified)

    # 4. outcome pattern -> development label (never passed to the classifier)
    added, reasons = [], {}
    for part in parts:
        s, g, opp = part['search']['found'], part['top5']['found'], part['opposite']
        label, why = None, 'neither way gives the requested information'
        if g:
            if opp.get('original_answer', {}).get('already_stated', True):
                why = 'generator gives it, but the original answer already states it (or the check is unsure)'
            elif part['answer_status'] == 'addressed' and part['plan_conflict']:
                label, why = 'E13', 'asked alone over the same top 5, the generator gives the passage version; the original answer conflicted'
            else:
                label, why = 'E12', 'asked alone over the same top 5, the generator gives it; the original answer did not'
        elif s:
            if opp.get('original_passages', {}).get('already_stated', True):
                why = 'search finds it, but the original top 8 already states it (or the check is unsure)'
            else:
                label, why = 'E4', 'only a fresh focused search finds it; the original top 8 and the generator do not give it'
        part['outcome'], part['outcome_reason'] = label, why
        if label and label not in listed and label not in added:
            added.append(label)
            reasons[label] = why
    for part in parts:
        part.pop('_seen', None)
    record.update(tests=parts, test='+'.join(sorted({p['outcome'] for p in parts if p['outcome']})) or None,
                  labels=listed + added, added=added, reasons=reasons,
                  decision=('add ' + ', '.join(added)) if added else 'nothing added')
    return record
