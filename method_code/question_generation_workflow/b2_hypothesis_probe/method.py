"""B2-H: the user's hypothesis-driven dynamic follow-up questions (B2_method_with_references.md, 2026-12-05),
asking the REAL Dragon Ball RAG. GOLD-FREE: uses trace_view only (question, original answer, top 8 + which 5 the
generator saw) and the RAG's answers to its own follow-ups. Output becomes B0+B2 classifier evidence; the label
probabilities stay inside QG and are never passed on. Every constant is in config.py (C.*).

v2 (2026-12-06, after run r1): (a) verdict check: punctuation/whitespace-insensitive quotes, quotes over several
named chunks, anchor names/years looked up in returned text + quotes + cited documents (not the follow-up question), a
sentence-case first word of the target is not a name; (b) filter: no "search" for a target whose evidence is already
in the top 8; (c) the model gives p_found and if_found only, code derives if_not_found (expected posterior = prior);
(d) cost: candidates are reused across rounds (CANDIDATE_MODE), N_CANDIDATES per call, if_found for uncertain labels only;
before an EIG stop decided on reused candidates, one new candidates call (record['eig_refreshes']).

Per case:
  1. Hypotheses (1 call): requirements, atomic claims linked to a top-8 passage (quote checked by code), and an
     independent probability per label for the 12 labels a question can inform (prompts.LABELS).
  2. Candidates: N_CANDIDATES questions from six families, each with one RAG action (fresh search, or the generator
     over the original top 5), a target, target_ref, p_found and if_found (uncertain labels only).
     When: mode "reuse" (default) calls the model on round 1, when no unasked candidate passes the filter, or when the
     last outcome surprised (|found - p_found| > REPLAN_SURPRISE); a new call replaces the old pool. "every" = a call
     each round (run r1); "once" = one call per case (ablation).
  3. Filter (code, before selection): unknown family/action; trivial (< MIN_QUESTION_WORDS words); search on a target
     whose evidence is in the top 8 (covered_refs); layer 1 = same (family, action, target_ref) already asked; layer 2
     = ROUGE-L > ROUGE_L_MAX vs an asked question of the same family and action (same or missing target) or vs the
     original question; label words; a PRESUPPOSE_SPAN-word span of the original answer. If a new call yields nothing
     that passes, ONE retry call told what was rejected and why.
  4. Selection (code): one-step (greedy) expected information gain, H(P) = sum of binary entropies over the labels:
        EIG(q) = H(P) - [ p_found * H(P | found) + (1 - p_found) * H(P | not found) ]
     with P(not found) derived by outcomes(): (prior - p_found * p_f) / (1 - p_found), clipped.
  5. Ask the real RAG, judge, update: search -> up to MAX_NEW_PASSAGES new passages not in the top 8;
     generator_top5 -> the RAG's answer over the original top 5. The v8 judge prompt says yes/no with quotes;
     check_verdict() accepts a yes. Unsure counts as not found. Probabilities become the observed outcome's values.
  Stop: MAX_QUESTIONS, no label left in UNCERTAIN, best EIG below MIN_EIG, or no candidate passes.

Datasets (2026-12-09): a profile (profiles.py) sets the retrieved-list size (Dragon Ball 8, mtRAG 20), the labels and
families a follow-up can inform, and the earlier conversation of multi-turn cases. Dragon Ball prompts are unchanged.
case_steps() is the method as a generator: it yields each probe (action + question) and receives the RAG's raw reply,
so a driver can ask one RAG directly (run_case, Dragon Ball) or batch the probes of many cases per round through a
file-based runner (run_mtrag.py, mtrag_probe_v1 files). Both drivers give the same record for the same replies.
"""
from math import log2
import json
import random
import re

from . import config as C
from . import prompts as P
from .profiles import DRAGONBALL, dragonball_view
from .config import MAX_NEW_PASSAGES, MAX_QUESTIONS, MIN_EIG, RETRIEVE_K, ROUGE_L_MAX, UNCERTAIN  # noqa: F401
from b2_label_pair_probe.method_v5 import ALLOWED_CASE_FIELDS, trace_view  # noqa: F401
from b2_label_pair_probe.method_v6 import _norm
from b2_label_pair_probe.method_v8 import anchors

FILL_IF_FOUND_NOTE = (
    "REPAIR (your last reply, shown in last_candidates): no candidate gave if_found, so no question can be scored and"
    " none will be asked. Reply again with candidates (you may keep the same questions). For EACH candidate, if_found"
    " must name at least one of the uncertain labels ({labels}) with the probability that label would have if the"
    " system returns the target. If finding the target would not change a label, choose a question whose answer would.")

VERSION = 'b2h_goldfree_v2'   # r1 = 'b2h_goldfree'; v2 (2026-12-06): verdict check, search filter, derived if_not_found, reuse
LABEL_WORDS = re.compile(r'\bE(1[0-6]|[1-9])\b|overchunk|underchunk|context mismatch|missed retrieval|low relevance|'
                         r'semantic drift|low recall|low precision|abstention|fabricat|parametric|incomplete answer|'
                         r'misinterpret|misalign|chronological|numerical error|hallucinat', re.I)


def clip(p):
    try:
        return min(C.CLIP[1], max(C.CLIP[0], float(p)))
    except (TypeError, ValueError):
        return C.DEFAULT_PROB


def entropy(probs):
    return sum(-p * log2(p) - (1 - p) * log2(1 - p) for p in probs.values())


def posterior(probs, shifts):
    out = dict(probs)
    for s in shifts or []:
        if s.get('label') in out:
            out[s['label']] = clip(s.get('p'))
    return out


def feasible_found(probs, cand):
    """mtrag_gen_v4: if_found kept inside the range for which if_not_found = (prior - p_found*p_f)/(1 - p_found)
    lies in CLIP, so the expected posterior equals the prior with no clipping afterwards. The range always holds the
    prior itself. Returns (shifts to use, adjustments [label, given, used])."""
    pf = clip(cand.get('p_found'))
    lo, hi = C.CLIP
    used, adjusted = [], []
    for s_ in cand.get('if_found') or []:
        lab = s_.get('label')
        if lab not in probs:
            continue
        q, given = probs[lab], clip(s_.get('p'))
        a, b = max(lo, (q - (1 - pf) * hi) / pf), min(hi, (q - (1 - pf) * lo) / pf)
        val = min(max(given, a), b)
        if abs(val - given) > 1e-9:
            adjusted.append([lab, round(given, 4), round(val, 4)])
        used.append(dict(label=lab, p=val))
    return used, adjusted


def outcomes(probs, cand, feasible=False):
    """(p_found, probabilities if found, probabilities if not found). The model gives only p_found and if_found; code
    derives if_not_found so that the expected posterior equals the prior for every label the candidate names:
        p_nf = (prior - p_found * p_f) / (1 - p_found), clipped to CLIP.
    Labels the candidate does not name keep their current value in both outcomes."""
    pf = clip(cand.get('p_found'))
    found = posterior(probs, feasible_found(probs, cand)[0] if feasible else cand.get('if_found'))
    not_found = dict(probs)
    for lab in probs:
        if found[lab] != probs[lab]:
            not_found[lab] = clip((probs[lab] - pf * found[lab]) / (1 - pf))
    return pf, found, not_found


def eig(probs, cand, feasible=False):
    pf, found, not_found = outcomes(probs, cand, feasible)
    return entropy(probs) - (pf * entropy(found) + (1 - pf) * entropy(not_found))


def _tokens(text):
    return re.findall(r'\w+', (text or '').lower())


def rouge_l(a, b):
    """ROUGE-L F1 over word tokens (longest common subsequence)."""
    a, b = _tokens(a), _tokens(b)
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    return 0.0 if lcs == 0 else 2 * lcs / (len(a) + len(b))


def target_ids(view, hypotheses):
    return ({f'R{i}' for i in range(1, len(hypotheses.get('requirements', [])) + 1)} |
            {f'C{i}' for i in range(1, len(hypotheses.get('claims', [])) + 1)} | {p['chunk_id'] for p in view['top8']})


def covered_refs(view, hypotheses):
    """Requirement ids whose support_chunk_id is a top-8 passage, and claim ids whose source quote was verified in a
    top-8 passage: their evidence is already in the original top 8."""
    top8 = {p['chunk_id'] for p in view['top8']}
    return ({f'R{i}' for i, r in enumerate(hypotheses.get('requirements', []), 1) if r.get('support_chunk_id') in top8} |
            {f'C{i}' for i, c in enumerate(hypotheses.get('claims', []), 1) if c.get('quote_verified')})


SEARCH_COVERED = 'search for a target whose evidence is already in the top 8'


def reject_reason(cand, view, asked, known_refs=None, covered=(), families=P.FAMILIES, actions=P.ACTIONS):
    """asked: earlier rounds as dicts with question, family, action, target_ref. covered: covered_refs().
    families / actions: those allowed for this case (profile.families_for / actions_for). Returns a reason or None."""
    q = (cand.get('question') or '').strip()
    if cand.get('family') not in families or cand.get('action') not in actions:
        return 'unknown family or action'
    if len(q.split()) < C.MIN_QUESTION_WORDS:
        return 'trivial question'
    ref = (cand.get('target_ref') or '').strip()
    if known_refs is not None and ref not in known_refs:
        ref = ''
    cand['target_ref'] = ref
    if cand['action'] == 'search' and ref in covered:   # a search keeps only NEW passages: it cannot find it again
        return SEARCH_COVERED
    scope = (cand['family'], cand['action'])
    for h in asked:
        if ref and (h['family'], h['action'], h.get('target_ref', '')) == scope + (ref,):
            return 'layer 1: same family, action and target already asked'
    for h in asked:
        href = h.get('target_ref', '')
        if (h['family'], h['action']) == scope and (not ref or not href or ref == href) \
                and (_norm(q) == _norm(h['question']) or rouge_l(q, h['question']) > ROUGE_L_MAX):
            return 'layer 2: near-duplicate of an asked question'
    if _norm(q) == _norm(view['question']) or rouge_l(q, view['question']) > ROUGE_L_MAX:
        return 'layer 2: near-duplicate of the original question'
    if LABEL_WORDS.search(q):
        return 'label leak'
    words = re.findall(r'\w+', view['answer'].lower())
    qn = ' '.join(re.findall(r'\w+', q.lower()))
    n = C.PRESUPPOSE_SPAN
    if any(' '.join(words[i:i + n]) in qn for i in range(len(words) - n + 1)):
        return 'presupposes the original answer'
    return None


def uncertain(probs):
    return [k for k, p in probs.items() if UNCERTAIN[0] <= p <= UNCERTAIN[1]]


PROBE_ERROR = 'probe_error'   # a driver sends this when the RAG runner failed on a probe


def probe_of(cand):
    """What the RAG is asked (action, question), plus the family for the driver's request record (not sent to the RAG)."""
    return dict(action=cand['action'], question=cand['question'], family=cand['family'])


def call_rag(rag, view, probe, profile=DRAGONBALL):
    """Direct driver: ask a RAG object (Dragon Ball local RAG or a fake). The raw reply is a list of {chunk_id, text}
    records for a search, the answer text for generator_top5."""
    if probe['action'] == 'search':
        return rag.retrieve_records(probe['question'], profile.retrieve_k)
    if probe['action'] == 'generator_history':
        raise ValueError('generator_history needs a multi-turn runner (run_mtrag.py)')
    return rag.answer_with_context(probe['question'], view['top5'])


def ask(rag, view, cand, profile=DRAGONBALL):
    """Ask the real RAG one way; return the observation and the judge items."""
    return observe(view, cand, call_rag(rag, view, probe_of(cand), profile), profile)


def observe(view, cand, raw, profile=DRAGONBALL):
    """Turn the RAG's raw reply into the observation and the judge items. raw: records (search) or answer text;
    PROBE_ERROR when the runner could not answer (then nothing is judged and the probabilities stay as they were)."""
    if raw is PROBE_ERROR:
        return dict(probe_error=True), []
    top8 = {p['chunk_id']: p['text'] for p in view['top8']}
    if cand['action'] == 'search':
        records = list(raw or [])[:profile.retrieve_k]
        new = [dict(chunk_id=r['chunk_id'], text=r['text']) for r in records
               if r['chunk_id'] not in top8][:profile.max_new_passages]
        obs = dict(retrieved=[r['chunk_id'] for r in records], new_passages=new,
                   seen=dict(top8, **{r['chunk_id']: r['text'] for r in records}))
        items = [(r['chunk_id'], dict(kind='passage', requested=cand['target'], text=r['text']), r['text']) for r in new]
    else:
        answer = raw if isinstance(raw, str) else ''
        obs = dict(answer=answer)
        items = [(None, dict(kind='answer', requested=cand['target'], text=answer,
                             passages=[dict(chunk_id=p['chunk_id'], text=p['text']) for p in view['top5']]), answer)]
    return obs, items


def norm_loose(text):
    """Lower case, curly quotes made straight, every run of punctuation/whitespace made one space (verdict check)."""
    text = (text or '').replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    return ' '.join(re.findall(r"\w+", text.lower()))


def quote_in(quote, text):
    """A quote counts if, after norm_loose, it has at least QUOTE_MIN_CHARS characters and appears in the text."""
    q = norm_loose(quote)
    return len(q) >= C.QUOTE_MIN_CHARS and q in norm_loose(text)


def chunk_ids(field):
    """The judge may name several chunks: '1_2', '1_2; 1_3', '[1_2, 1_3]'."""
    return [c for c in re.split(r'[\s,;\[\]]+', field or '') if c]


def quote_pieces(quote):
    """A quote may join sentences from different chunks: split at sentence ends and ellipses."""
    return [p for p in re.split(r'(?<=[.!?])\s+|\.\.\.|\u2026', quote or '') if norm_loose(p)]


def multi_chunk_quote(quote, passages):
    """Every piece of the quote appears in one of the passages, and at least one piece is long enough on its own."""
    pieces = quote_pieces(quote)
    return bool(pieces) and any(len(norm_loose(p)) >= C.QUOTE_MIN_CHARS for p in pieces) and \
        all(any(norm_loose(p) in norm_loose(t) for t in passages) for p in pieces)


def target_anchors(target, question):
    """Years and names of the target (pair probe v8 anchors), except a capitalized FIRST word of the target that is not
    written capitalized in the follow-up question: that is sentence case ("Order of events"), not a name."""
    a = anchors(target or '')
    first = re.findall(r"[\w&.'-]+", target or '')[:1]
    if first:
        word = re.sub(r"['’]s$", '', first[0]).strip(".'’")
        if word in a['names'] and not re.search(r'\b' + re.escape(word) + r'\b', question or ''):
            a['names'] = [n for n in a['names'] if n != word]
    return a


def anchored(target, question, text):
    a, t = target_anchors(target, question), norm_loose(text)
    return all(y in t for y in a['years']) and all(norm_loose(n) in t for n in a['names'])


def document_text(chunk_id, chunks, doc_of):
    """The chunk plus every other chunk of the same document in `chunks` (pair probe v8, with the dataset's doc_of)."""
    doc = doc_of(chunk_id)
    first = [chunks[chunk_id]] if chunk_id in chunks else []
    return ' '.join(first + [t for c, t in chunks.items() if c != chunk_id and doc_of(c) == doc])


def check_verdict(v, chunk, text, question, target, top8, top5, seen, doc_of=DRAGONBALL.doc_of):
    """Code check of one judge "yes" (None = accepted, else the reason).
    chunk: the new passage judged (search) or None (generator answer); text: that passage or the answer;
    seen: chunk_id -> text of every passage the system returned or originally retrieved (document anchor pool)."""
    info = (v.get('information') or '').strip()
    if chunk is None:
        named = [c for c in chunk_ids(v.get('passage_chunk_id')) if c in top5]
        passage_ok = bool(named) and multi_chunk_quote(v.get('passage_quote'), [top5[c] for c in named])
        docs = ' '.join(document_text(c, top8, doc_of) for c in named)
    else:
        named, passage_ok, docs = [chunk], False, document_text(chunk, seen, doc_of)
    text_ok = quote_in(v.get('text_quote'), text) or (passage_ok and len(norm_loose(info)) >= 2 and
                                                      norm_loose(info) in norm_loose(text))
    if not (info and text_ok):
        return 'quote not found verbatim'
    if chunk is None and not passage_ok:
        return 'passage quote not found in the named top-5 passage'
    # names and years of the target: in the returned text, the quotes or the cited documents. NOT the follow-up
    # question: the model wrote both the question and the target, so their names would always match.
    pool = ' '.join([text, v.get('text_quote') or '', v.get('passage_quote') or '', docs])
    if not anchored(target, question, pool):
        return 'names or years of the target are not in the text'
    return None


def judge(llm, view, cand, obs, items, profile=DRAGONBALL):
    """v8 judge prompt + code checks (check_verdict)."""
    if not items:
        return []
    top8 = {p['chunk_id']: p['text'] for p in view['top8']}
    top5 = {p['chunk_id']: p['text'] for p in view['top5']}
    reply = llm('judge', P.JUDGE_SYSTEM, P.judge_user(view, [i[1] for i in items]), P.JUDGE_SCHEMA)
    by_index = {v['index']: v for v in reply.get('verdicts', []) if isinstance(v.get('index'), int)}
    verdicts = []
    for k, (chunk, _, text) in enumerate(items):
        v = by_index.get(k, {})
        reason = check_verdict(v, chunk, text, cand['question'], cand['target'], top8, top5, obs.get('seen', top8),
                               profile.doc_of) \
            if v.get('verdict') == 'yes' else None
        verdicts.append(dict(chunk_id=chunk, verdict=v.get('verdict', 'missing_verdict'),
                             accepted=v.get('verdict') == 'yes' and reason is None, information=v.get('information', ''),
                             text_quote=v.get('text_quote', ''), passage_chunk_id=v.get('passage_chunk_id', ''),
                             passage_quote=v.get('passage_quote', ''), rejected_reason=reason))
    return verdicts


FILTER_KEYS = ('layer 1', 'layer 2', 'search covered', 'other')


def filter_key(reason):
    return reason.split(':')[0] if reason.startswith('layer') else 'search covered' if reason == SEARCH_COVERED else 'other'


def run_case(case, main=None, labels=None, llm=None, rag=None, select='eig', seed=0, max_questions=MAX_QUESTIONS,
             candidate_mode=None, profile=DRAGONBALL, view=None):
    """Direct driver (Dragon Ball): every probe goes straight to `rag`. main/labels (ours_v2) are recorded for the
    development measure only; they never steer the questions. candidate_mode: config.CANDIDATE_MODE by default
    ('reuse' | 'every' | 'once'). view: a ready gold-free view (default: dragonball_view(case))."""
    view = view if view is not None else dragonball_view(case)
    steps = case_steps(view, llm, main, labels, select, seed, max_questions, candidate_mode, profile)
    try:
        probe = next(steps)
        while True:
            probe = steps.send(call_rag(rag, view, probe, profile))
    except StopIteration as done:
        return done.value


def case_steps(view, llm, main=None, labels=None, select='eig', seed=0, max_questions=MAX_QUESTIONS,
               candidate_mode=None, profile=DRAGONBALL):
    """The method for one case, as a generator: yields probe_of(chosen) and expects the RAG's raw reply back
    (call_rag shape); returns the record (StopIteration.value). Model calls are made inside, through `llm`."""
    mode = candidate_mode or C.CANDIDATE_MODE
    rng = random.Random(seed)
    families, actions = profile.families_for(view), profile.actions_for(view)
    gen = profile.generation_only
    if gen:
        from . import gen_probe as G
    if profile.diagnostic_v5:
        from . import diagnostic_v5 as V5
    if profile.clean_questions:
        from . import diagnostic_v7 as V7
    if profile.plain_questions:
        from . import diagnostic_v8 as V8
    if profile.suspects_first:
        from . import diagnostic_v9 as V9
    if profile.ask_unclear:
        from . import diagnostic_v10 as V10
    record = dict(version=VERSION, profile=profile.name, select=select, candidate_mode=mode, inputs=list(profile.inputs),
                  ours_v2_main=main, ours_v2_labels=list(labels or []), final=main, added=[], labels=list(labels or []),
                  test=None)
    need_first = None   # mtrag_gen_v4: the need is resolved (answer-blind) before the hypotheses call
    user_need = None
    if profile.need_first:
        cand0, rec0 = G.need_candidate(view, llm, max_questions, profile)
        if not cand0 or cand0.get('one_reading'):   # one_reading: mtrag_gen_v10 asks an ambiguous need too
            chk = G.readings_check(view, llm, rec0, profile)
            if chk:
                rec0['readings_check'] = dict(chk, finding=G.finding_readings(rec0, chk))
        need_first = (cand0, rec0)
        user_need = dict(act=rec0.get('act', ''), need_status=rec0.get('need_status', ''), need=rec0.get('need', ''),
                         readings=[r.get('reading', '') for r in rec0.get('readings') or []])
    hyp = llm('hypotheses', P.hyp_system(profile), P.hyp_user(view, profile, user_need), P.hyp_schema(profile))
    if profile.diagnostic_v5:
        V5.prepare_hypotheses(hyp, view)
        record['diagnostic_policy'] = V5.POLICY
    top8 = {p['chunk_id']: p['text'] for p in view['top8']}
    for c in hyp.get('claims', []):   # claim-source links: keep the link only if the quote is in that passage
        c['quote_verified'] = bool(c.get('source_chunk_id') in top8 and quote_in(c.get('source_quote'), top8[c['source_chunk_id']]))
    probs = {lab: C.DEFAULT_PROB for lab in profile.labels}
    for row in hyp.get('probabilities', []):
        if row.get('label') in probs:
            probs[row['label']] = clip(row.get('p'))
    record.update(hypotheses=hyp, initial_probabilities=dict(probs))
    suspects, waiting, suspects_closed = [], [], None   # mtrag_gen_v9: claims with doubtful support, asked first
    if profile.suspects_first:
        suspects = V9.suspects(hyp, view)
        record['suspects'] = suspects
    rounds, asked, stop, refs, covered = [], [], None, target_ids(view, hyp), covered_refs(view, hyp)
    filtered = dict.fromkeys(FILTER_KEYS, 0)   # rejection events (each candidate is rejected at most once)
    retries, calls = [], []                   # calls: every candidates call, with why it was made
    eig_refreshes = []                        # low EIG on reused candidates -> one new call before stopping
    fill_calls = []                           # v10_iffound: repair calls when no candidate gave if_found
    pool = []                                 # unasked candidates that passed the filter so far
    need_done = False                          # mtrag_gen_v4: need check already made

    def used():
        return sum(r.get('n_probes', 1) for r in rounds)

    def reserve():
        """mtrag_gen_v2: questions kept for the need check (asked once, after the loop); 0 for every other profile."""
        return (2 if view.get('history') else 1) if profile.need_check and not need_done else 0

    def screen(cands):
        """Filter against everything asked so far; count rejections; return the survivors."""
        ok = []
        for c in cands:
            c['rejected'] = V7.clean_question(c, refs, view) if profile.clean_questions else None
            if profile.plain_questions and not c['rejected']:
                c['rejected'] = V8.reject(c, view)
            c['rejected'] = c['rejected'] or reject_reason(c, view, asked, refs, covered, families, actions)
            if profile.diagnostic_v5 and not c['rejected']:
                c['rejected'] = V5.bind_candidate(c, hyp, user_need, asked)
            if gen and not c['rejected']:
                left = max_questions - used() - reserve()
                if profile.need_check and G.cost(c) > left:
                    c['rejected'] = 'quota reserved for the need check'
                else:
                    c['rejected'] = G.reject_gen(c, view, left, bool(view.get('history')))
            if c['rejected']:
                filtered[filter_key(c['rejected'])] += 1
            else:
                ok.append(c)
        return ok

    def propose(stage, history, rejected=None):
        unsure = uncertain(probs) or (list(V9.FALLBACK_LABELS) if waiting else [])
        system = P.cand_system(profile, bool(view.get('history'))) if profile.generation_only else P.cand_system(profile)
        schema = P.cand_schema(unsure, families, profile.labels, actions) if profile.need_check else \
            P.cand_schema_gen(unsure, families, profile.labels, actions) if profile.generation_only else \
            P.cand_schema(unsure, families, profile.labels)   # other profiles: schema unchanged
        if profile.diagnostic_v5:
            schema = V5.cand_schema(schema)
        user = P.cand_user(view, hyp, probs, history, rejected, covered, profile, user_need)
        if waiting:
            user = V9.cand_user(user, waiting, unsure)
        reply = llm(stage, system, user, schema)
        out = parse(reply, stage, unsure)
        if profile.fill_if_found and unsure and out and not any(c['if_found'] for c in out):
            # v10_iffound: no candidate predicts any label change -> EIG 0 for all; ask once for the predictions
            repair = dict(json.loads(user), repair_last_reply=FILL_IF_FOUND_NOTE.format(labels=', '.join(unsure)),
                          last_candidates=reply.get('candidates', [])[:C.N_CANDIDATES])
            fixed = parse(llm(stage + '_fill_if_found', system, json.dumps(repair, ensure_ascii=False), schema),
                          stage, unsure)
            fill_calls.append(dict(before_turn=len(rounds) + 1, stage=stage, recovered=any(c['if_found'] for c in fixed)))
            if any(c['if_found'] for c in fixed):
                out = fixed
        return out

    def parse(reply, stage, unsure):
        out = []
        for c in reply.get('candidates', [])[:C.N_CANDIDATES]:
            c = dict(c, retry=stage == 'candidates_retry', proposed_before_turn=len(rounds) + 1)
            c['if_found'] = [x for x in c.get('if_found') or [] if x.get('label') in unsure]   # uncertain labels only
            out.append(c)
        return out

    def need_round():
        """mtrag_gen_v2+: one need check (no probability update, no label forced). v4: run before the loop; an
        ambiguous / insufficient need gets a readings check (which readings the original answer responds to)."""
        cand, need_record = need_first or G.need_candidate(view, llm, max_questions - used(), profile)
        record['need_check'] = need_record
        if cand:
            obs, verdict = yield from G.ask(view, cand, llm, profile)
            error = bool(verdict.get('error'))
            unknown = bool(profile.unknown_outcome and not verdict['found'] and not error and
                           (verdict.get('observation_unknown') or
                            any(x['addresses_need'] == 'unverified' for x in verdict.get('answers') or [])))
            rounds.append(dict(turn=len(rounds) + 1, family=cand['family'], action=cand['action'],
                               question=cand['question'], target='', target_ref='', eig=None, p_found=None,
                               candidate_source='need check', forced_need_check=True, derived_if_not_found={},
                               observation=obs, verdicts=[verdict],
                               outcome='error' if error else 'unknown' if unknown else
                               'found' if verdict['found'] else 'not_found',
                               not_found_kind=None, surprise=0.0, probabilities_before=dict(probs),
                               probabilities_after=dict(probs), entropy_before=round(entropy(probs), 4),
                               entropy_after=round(entropy(probs), 4), candidates=[], n_probes=G.cost(cand),
                               need=cand['need'], need_quote=cand['need_quote'],
                               question_in_conversation=cand['question_in_conversation'],
                               **({'act': cand['act']} if 'act' in cand else {}),
                               finding=G.finding_need_v2(cand, verdict) +
                               (V10.NOTE if cand.get('one_reading') and not error else '')))
            asked.append(dict(question=cand['question'], family=cand['family'], action=cand['action'], target_ref='',
                              **({'forced_need_check': True} if profile.diagnostic_v5 else {})))
        return need_record

    if profile.need_first:   # mtrag_gen_v4: the need is fixed first and shown to every candidates call
        yield from need_round()   # its probe is the first one asked
        need_done = True
    while True:
        if used() >= max_questions - reserve():
            stop = 'question limit'
            break
        if profile.suspects_first and not suspects_closed:
            waiting = V9.pending(suspects, rounds)
        if not uncertain(probs) and not waiting:
            stop = 'no label left uncertain'
            break
        history = [dict(question=r['question'], family=r['family'], action=r['action'], target=r['target'],
                        target_ref=r['target_ref'], outcome=r['outcome'],
                        **({'finding': r['finding']} if 'finding' in r else {}),
                        **({'focus_key': r.get('focus_key', ''), 'diagnostic_contrast': r.get('diagnostic_contrast', '')}
                           if profile.diagnostic_v5 else {})) for r in rounds]
        pool = screen(pool)
        surprised = bool(rounds) and rounds[-1]['surprise'] > C.REPLAN_SURPRISE
        why = ('first round' if not calls else None) if mode == 'once' else \
            'every round' if mode == 'every' else \
            'first round' if not calls else 'no reusable candidate' if not pool else \
            'surprising outcome' if surprised else None
        if waiting and not why and not V9.eligible(pool, waiting):
            why = 'no reusable candidate about a suspect claim'
        def fresh_call(reason):
            """A new candidates call (+ one retry if nothing passes); returns (all proposed, survivors)."""
            proposed = propose('candidates', history)
            ok = screen(proposed)           # a new call replaces the old pool (its predictions may be stale)
            calls.append(dict(before_turn=len(rounds) + 1, reason=reason, retry=False))
            if waiting and ok and not V9.eligible(ok, waiting):   # v9: usable, but none is about a suspect claim
                kept, ok = ok, []
            else:
                kept = []
            if not ok:   # one retry, telling the model what was rejected and why
                rejected = [dict(question=c.get('question', ''), family=c.get('family', ''), action=c.get('action', ''),
                                 target_ref=c.get('target_ref', ''), reason=c['rejected'] or V9.NOT_FIRST) for c in proposed]
                more = propose('candidates_retry', history, rejected or [dict(reason='no candidate was proposed')])
                proposed += more
                recovered = screen(more)
                ok = recovered + kept
                calls.append(dict(before_turn=len(rounds) + 1, reason='retry', retry=True))
                retries.append(dict(before_turn=len(rounds) + 1, rejected=len(rejected), recovered=bool(recovered)))
            for c in ok:
                c['eig'] = round(eig(probs, c, profile.feasible_eig), 4)
            return proposed, ok

        new = []
        if why:
            new, pool = fresh_call(why)
        first = V9.eligible(pool, waiting) if waiting else []
        if waiting and not first:   # nothing usable about the suspects after the retry: continue as v8
            suspects_closed, waiting = 'no usable question about the remaining suspects', []
            if not uncertain(probs):
                stop = 'no label left uncertain'
                break
        if not pool:
            stop = 'no candidate passed the filter (after one retry)' if why else 'no candidate left (no new call in this mode)'
            break
        for c in pool:
            c['eig'] = round(eig(probs, c, profile.feasible_eig), 4)
        if first:
            chosen = V9.eligible(pool, waiting)[0]   # suspect order first, then EIG; no EIG or uncertainty stop
        elif select == 'random':
            chosen = rng.choice(pool)
        elif select == 'first':
            chosen = pool[0]
        else:
            chosen = max(pool, key=lambda c: c['eig'])
            if chosen['eig'] < MIN_EIG and not why and mode == 'reuse':
                # the low EIG comes from kept candidates written in an earlier round: ask for new ones once first
                why = 'low EIG on reused candidates'
                new, pool = fresh_call(why)
                chosen = max(pool, key=lambda c: c['eig']) if pool else None
                eig_refreshes.append(dict(before_turn=len(rounds) + 1,
                                          recovered=bool(chosen) and chosen['eig'] >= MIN_EIG))
                if chosen is None:
                    stop = 'no candidate passed the filter (after one retry)'
                    break
            if chosen['eig'] < MIN_EIG:
                stop = 'expected information gain too small'
                break
        considered = [dict(c) for c in pool] + [dict(c) for c in new if c.get('rejected')]
        pool = [c for c in pool if c is not chosen]
        extra = {}
        if gen:   # generator over the same 5 passages (a pair = two probes), richer judge (gen_probe.py)
            obs, verdict = yield from G.ask(view, chosen, llm, profile)
            verdicts, found, error, not_found_kind = [verdict], verdict['found'], bool(verdict.get('error')), None
            key = 'addresses_need' if chosen['family'] == 'NEED_ALIGNMENT' else 'gives_target'
            unknown = bool(profile.unknown_outcome and not found and not error and
                           (verdict.get('observation_unknown') or
                            any(x[key] == 'unverified' for x in verdict.get('answers') or [])))
            extra = dict(n_probes=G.cost(chosen), need=chosen.get('need', ''),
                         question_in_conversation=(chosen.get('question_in_conversation') or '').strip()
                         if chosen['action'] == G.PAIR else '', finding=G.finding(chosen, verdict))
            if profile.diagnostic_v5:
                extra.update(focus_key=chosen['focus_key'], original_claim_id=chosen.get('original_claim_id', ''),
                             original_claim_quote=chosen.get('original_claim_quote', ''),
                             diagnostic_contrast=chosen['diagnostic_contrast'])
                if chosen.get('question_as_proposed'):   # mtrag_gen_v7: an internal id was cut out
                    extra['question_as_proposed'] = chosen['question_as_proposed']
            if profile.suspects_first:
                extra['suspect'] = next((s for s in suspects if s['ref'] == chosen['target_ref']), None) if first else None
                if not error:
                    extra['finding'] += V9.finding_note(extra['suspect'])
        else:
            raw = yield probe_of(chosen)
            obs, items = observe(view, chosen, raw, profile)
            verdicts = judge(llm, view, chosen, obs, items, profile)
            found = any(v['accepted'] for v in verdicts)
            error = bool(obs.get('probe_error'))
            # log only (not sent to U1, not used by EIG): why a search came back "not found"
            unknown = False
            not_found_kind = None if found or error or chosen['action'] != 'search' else (
                'no_new_passage' if not obs['new_passages'] else 'new_passages_unsupported')
        before = dict(probs)
        pf, if_found, if_not_found = outcomes(probs, chosen, profile.feasible_eig)
        if profile.feasible_eig:
            extra['if_found_adjusted'] = feasible_found(before, chosen)[1]
        probs = before if error or unknown else if_found if found else if_not_found
        obs.pop('seen', None)
        rounds.append(dict(turn=len(rounds) + 1, family=chosen['family'], action=chosen['action'],
                           question=chosen['question'].strip(), target=chosen['target'],
                           target_ref=chosen['target_ref'], eig=chosen['eig'], p_found=pf,
                           candidate_source='new call' if why else 'reused',
                           derived_if_not_found={k: round(v, 4) for k, v in if_not_found.items() if v != before[k]},
                           observation=obs, verdicts=verdicts,
                           outcome='error' if error else 'unknown' if unknown else 'found' if found else 'not_found',
                           not_found_kind=not_found_kind,
                           surprise=0.0 if error or unknown else round(abs(float(found) - pf), 4),
                           probabilities_before=before, probabilities_after=dict(probs),
                           entropy_before=round(entropy(before), 4), entropy_after=round(entropy(probs), 4),
                           candidates=considered, **extra))
        asked.append(dict(question=chosen['question'], family=chosen['family'], action=chosen['action'],
                          target_ref=chosen['target_ref'],
                          **({'focus_key': chosen['focus_key']} if profile.diagnostic_v5 else {})))
    if profile.need_check and not need_done:
        yield from need_round()
    if profile.suspects_first:
        record['suspect_phase'] = dict(found=len(suspects), asked=sum(bool(r.get('suspect')) for r in rounds),
                                       closed=suspects_closed)
    record.update(rounds=rounds, stop=stop, final_probabilities=probs, questions=used(), filtered=filtered,
                  retries=retries, candidate_calls=calls, eig_refreshes=eig_refreshes,
                  **({'fill_if_found_calls': fill_calls} if profile.fill_if_found else {}),
                  decision=f'{used()} question(s); stop: {stop}')
    return record
