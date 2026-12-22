"""Generation-stage probes for the mtrag_gen profile (2026-12-10). Same method as method.case_steps (hypotheses, EIG,
filter); this file adds what differs when every probe goes to the generator over the SAME 5 original passages:

  1. REQUIREMENT_COVERAGE (E12)  the generator gives the requirement or not, AND the five passages state it or not.
     A requirement the passages do not state is evidence AGAINST an incomplete answer.
  2. CLAIM_SOURCING (E10/E13, numbers/dates/order too)  the follow-up answer is compared with the original claim:
     same / different / not_comparable, with a quote of the original answer.
  3. NEED_ALIGNMENT (E14)  the judge says whether each answer (and the ORIGINAL answer) responds to the need written
     out by QG. On turns with an earlier conversation it is a PAIR: the same need asked without the conversation
     (generator_top5) and as the user's next message inside the original conversation (generator_history).

Judge: one call per round (prompts.GEN_JUDGE_SYSTEM). Code checks every "yes"/"same"/"different" against verbatim
quotes (method.quote_in / multi_chunk_quote) and the target's names/years (method.anchored); a failed check makes the
field "unverified" and it never counts. "passages do not state it" and "original answer does not respond" cannot be
quote-checked: they are kept as the judge's reading and said so in the finding text.
found (for the EIG update): coverage/claim = an answer gives the target (verified); need = an answer responds (verified).
Gold-free: the judge sees only the view (question, answer, 5 passages, earlier conversation) and the follow-up answers.
"""
import json

from . import prompts as P

PAIR = 'generator_pair'
WAYS = {'generator_top5': 'without_conversation', 'generator_history': 'in_conversation'}


def probes(cand):
    """The probes a candidate is asked as (a pair = two probes)."""
    out = [dict(action='generator_top5', question=cand['question'].strip(), family=cand['family'])]
    if cand['action'] == PAIR:
        out.append(dict(action='generator_history', question=cand['question_in_conversation'].strip(),
                        family=cand['family']))
    return out


def cost(cand):
    return 2 if cand.get('action') == PAIR else 1


def need_candidate(view, llm, remaining, profile=None):
    """mtrag_gen_v2 need check: one answer-blind call writes the need; code checks it. Returns (candidate or None,
    record). Not asked (candidate None) when the need is ambiguous, its quote is not in the user's own words, the
    question is missing or names a failure type, or the questions left do not cover it."""
    from . import method as H
    from . import config as C
    full = bool(profile and profile.need_full_history)
    history = bool(view.get('history'))
    if full and P.history_chars(view) > C.NEED_HISTORY_MAX_CHARS:   # v3: never cut; too long -> recorded, no call
        return None, dict(need_status='insufficient_context', need='', need_quote='', quote_verified=False, readings=[],
                          question='', cost=2 if history else 1, remaining=remaining, asked=False,
                          reason=f'insufficient context: conversation over {C.NEED_HISTORY_MAX_CHARS} chars (not cut)',
                          history_chars=P.history_chars(view))
    v4 = bool(profile and profile.need_first)
    if profile and profile.diagnostic_v5:
        from . import diagnostic_v5 as V5
        system = P.NEED_SYSTEM_V4 + V5.NEED_NOTE
        if profile.clean_questions:
            from . import diagnostic_v7 as V7
            system += V7.NEED_NOTE
        if profile.plain_questions:
            from . import diagnostic_v8 as V8
            system += V8.NEED_NOTE
        reply = llm('need_check', system, P.need_user_v3(view), P.NEED_SCHEMA_V4)
    elif v4:   # v4: full conversation, the user's act, readings with supporting quotes
        reply = llm('need_check', P.NEED_SYSTEM_V4, P.need_user_v3(view), P.NEED_SCHEMA_V4)
    elif full:
        reply = llm('need_check', P.NEED_SYSTEM_V3, P.need_user_v3(view), P.NEED_SCHEMA_V3)
    else:
        reply = llm('need_check', P.NEED_SYSTEM, P.need_user(view), P.NEED_SCHEMA)
    need, quote = (reply.get('need') or '').strip(), (reply.get('need_quote') or '').strip()
    question = (reply.get('question') or '').strip()
    users = [view['question']] + [m['content'] for m in view.get('history') or [] if m['role'] == 'user']
    verified = any(quote_or_whole(quote, u) for u in users)
    record = dict(need_status=reply.get('need_status'), need=need, need_quote=quote, quote_verified=verified,
                  readings=list(reply.get('readings') or []), question=question,
                  cost=2 if history else 1, remaining=remaining)
    if full:
        record['history_chars'] = P.history_chars(view)
    if v4:
        record['act'] = reply.get('act')
        texts = [view['question']] + [m['content'] for m in view.get('history') or []]
        record['readings'] = [dict(reading=(r.get('reading') or '').strip(), support_quote=(r.get('support_quote') or '').strip(),
                                   support_verified=any(quote_or_whole(r.get('support_quote'), t) for t in texts))
                              for r in reply.get('readings') or [] if isinstance(r, dict)]
    if profile and profile.clean_questions:   # audit flag only; the question is still asked
        record['statement_form'] = V7.statement_form(record)
    if (profile and profile.keep_context and verified and question
            and reply.get('need_status') in ('clear', 'ambiguous')):   # mtrag_gen_v11: names + conversation context
        from . import diagnostic_v11 as V11
        need, question, record['v11'] = V11.revise(view, llm, need, question, reply.get('act'))
        record.update(need=need, question=question)
    one_reading = bool(profile and profile.ask_unclear and reply.get('need_status') == 'ambiguous')
    if one_reading:
        from . import diagnostic_v10 as V10
    reason = ('insufficient context: recorded, not asked' if reply.get('need_status') == 'insufficient_context' else
              'ambiguous need: recorded, not asked' if reply.get('need_status') != 'clear' and not one_reading else
              'need quote is not in the user\'s own words' if not verified else
              'no need or no question' if not need or len(question.split()) < 2 else
              'label leak' if H.LABEL_WORDS.search(question) or H.LABEL_WORDS.search(need) else
              'v10: the question asks the user back' if one_reading and V10.asks_back(question) else
              'question limit' if record['cost'] > remaining else None)
    record.update(asked=reason is None, reason=reason)
    if reason:
        return None, record
    if v4 and reply.get('act') not in P.NEED_ACTS:
        record.update(asked=False, reason='unknown act')
        return None, record
    cand = dict(family='NEED_ALIGNMENT', action=PAIR if history else 'generator_top5', question=question,
                question_in_conversation=question if history else '',   # the SAME text: only the conversation differs
                need=need, need_quote=quote, target='', target_ref='', p_found=None, if_found=[], forced_need_check=True)
    if v4:
        cand['act'] = reply['act']
    if one_reading:
        cand['one_reading'] = True
    return cand, record


def readings_check(view, llm, record, profile=None):
    """mtrag_gen_v4: for an ambiguous / insufficient-context need with at least two readings whose supporting
    quotes are in the conversation: which readings the ORIGINAL answer responds to. No RAG call. Returns the checked
    result or None (fewer than two verified readings: nothing to send)."""
    readings = [r for r in record.get('readings') or [] if r.get('support_verified') and r.get('reading')]
    if record.get('need_status') == 'clear' or len(readings) < 2:
        return None
    v5 = bool(profile and profile.diagnostic_v5)
    if v5:
        from . import diagnostic_v5 as V5
        reply = llm('readings_judge', P.READINGS_SYSTEM + V5.READINGS_NOTE,
                    P.readings_user(view, readings), V5.readings_schema())
        indexed, problems = V5.indexed(reply.get('readings'), len(readings))
        quotes, verified = V5.checked_quotes(reply.get('original_quotes'), view['answer'])
        return dict(readings=[dict(r, responds=indexed.get(i, {}).get('responds') if
                    indexed.get(i, {}).get('responds') in ('yes', 'partly', 'no') else 'unknown')
                    for i, r in enumerate(readings)], index_problems=problems,
                    original_quote=quotes[0] if quotes else '', original_quotes=quotes,
                    quote_verified=verified, reason=reply.get('reason', ''))
    reply = llm('readings_judge', P.READINGS_SYSTEM, P.readings_user(view, readings), P.READINGS_SCHEMA)
    # a reading the judge did not answer (missing, repeated index, or a value outside the enum) is 'unknown',
    # never a default 'no'; indexes outside the list are recorded and ignored
    rows = [r for r in reply.get('readings') or [] if isinstance(r, dict)]
    idx = [r.get('index') for r in rows]
    problems = dict(missing=[i for i in range(len(readings)) if i not in idx],
                    repeated=sorted({i for i in idx if isinstance(i, int) and idx.count(i) > 1}),
                    out_of_range=[i for i in idx if not (isinstance(i, int) and 0 <= i < len(readings))])
    by = {r['index']: r.get('responds') for r in rows if isinstance(r.get('index'), int) and idx.count(r['index']) == 1}
    quote = reply.get('original_quote') or ''
    verified = quote_or_whole(quote, view['answer'])
    return dict(readings=[dict(r, responds=by.get(i) if by.get(i) in ('yes', 'partly', 'no') else 'unknown')
                          for i, r in enumerate(readings)],
                index_problems={k: v for k, v in problems.items() if v},
                original_quote=quote if verified else '', quote_verified=verified, reason=reply.get('reason', ''))


def finding_readings(record, check):
    """Review finding for an ambiguous need: the readings with their support, and which the original answer
    responds to. No label names; the ambiguity is not resolved."""
    rs = check['readings']
    parts = [f"The user's message (\"{record.get('need_quote') or ''}\") can be read in {len(rs)} ways; the diagnostic "
             "step could not tell which one is meant, " +
             ('so a follow-up was asked for only one of them.' if record.get('asked') else 'so no follow-up was asked.')]
    for i, r in enumerate(rs, 1):
        parts.append(f"Reading {i}: {r['reading']} (supported by the conversation text \"{r['support_quote']}\").")
    if check['quote_verified']:
        said = {'yes': 'responds to', 'partly': 'partly responds to', 'no': 'does not respond to',
                'unknown': 'was not judged on'}
        evidence = (' '.join(f'Original answer excerpt: "{q}".' for q in check['original_quotes']) + ' '
                    if 'original_quotes' in check else f"The original answer's main point: \"{check['original_quote']}\". ")
        parts.append(evidence + 'Judge\'s reading: it ' +
                     '; '.join(f"{said.get(r['responds'], 'was not judged on')} reading {i}"
                               for i, r in enumerate(rs, 1)) + ' (not quote-checked).')
    else:
        parts.append("Which reading the original answer responds to could not be verified.")
    return ' '.join(parts)


def reject_gen(cand, view, remaining, has_history):
    """Extra filter of the generation-only profile (after method.reject_reason). Returns a reason or None."""
    from . import method as H
    fam, act = cand.get('family'), cand.get('action')
    if act == PAIR and fam != 'NEED_ALIGNMENT':
        return 'pair is for NEED_ALIGNMENT only'
    if has_history and fam == 'NEED_ALIGNMENT' and act != PAIR:
        return 'NEED_ALIGNMENT on a turn with a conversation must be a pair'
    if fam == 'NEED_ALIGNMENT' and not (cand.get('need') or '').strip():
        return 'NEED_ALIGNMENT without a need'
    if cost(cand) > remaining:
        return 'pair needs two questions'
    if act == PAIR:
        q2 = (cand.get('question_in_conversation') or '').strip()
        if len(q2.split()) < 2:
            return 'pair without question_in_conversation'
        if H.LABEL_WORDS.search(q2):
            return 'label leak'
        if H._norm(q2) == H._norm(view['question']):
            return 'layer 2: near-duplicate of the original question'
        if H._norm(q2) == H._norm(cand['question']):
            return 'pair asks the same text twice'
    return None


def ask(view, cand, llm, profile):
    """Generator part of one round: yields each probe, receives the raw reply; returns (observation, verdict)."""
    from . import method as H
    raws = []
    for probe in probes(cand):
        raws.append((yield probe))
    if any(r is H.PROBE_ERROR for r in raws):
        return dict(probe_error=True), dict(found=False, error=True)
    answers = [dict(way=WAYS[p['action']], question=p['question'], answer=r if isinstance(r, str) else '')
               for p, r in zip(probes(cand), raws)]
    if profile.diagnostic_v5:
        from . import diagnostic_v5 as V5
        user = V5.judge_user(view, cand, answers)
        reply = llm('judge_gen', V5.JUDGE_SYSTEM, user, V5.JUDGE_SCHEMA)
        if profile.repair_quotes:
            reply = repair_quotes(reply, view, cand, answers, llm, profile, V5, user)
    elif profile.need_full_history:   # v3: the need judge sees the full earlier conversation
        system, user = P.GEN_JUDGE_SYSTEM_V3, P.gen_judge_user_v3(view, cand, answers)
    else:
        system = P.GEN_JUDGE_SYSTEM_V2 if profile.need_check else P.GEN_JUDGE_SYSTEM
        user = P.gen_judge_user(view, cand, answers)
    if not profile.diagnostic_v5:
        reply = llm('judge_gen', system, user, P.GEN_JUDGE_SCHEMA)
    verdict = check(reply, view, cand, answers, profile)
    obs = dict(answers=answers)
    if isinstance(reply, dict) and '_quote_repair' in reply:   # v10_fix: kept in the run record only
        obs['quote_repair'] = reply['_quote_repair']
    return obs, verdict


QUOTE_REPAIR_NOTE = (
    "REPAIR (your last reply, shown in last_reply): for the follow-up answers listed in bad_answer_indexes, no quote was"
    " found in THAT follow-up answer's text. The quotes of answers[i] must be copied exactly from follow-up answer i"
    " (the 'answer' field with that index), not from the passages, the original answer or the question. If the"
    " follow-up answer is very short (e.g. 'Yes.' or 'No.'), quote the whole answer. Reply again with the full JSON;"
    " judge again from the texts.")


def repair_quotes(reply, view, cand, answers, llm, profile, V5, user):
    """mtrag_gen_v10_fix: when some follow-up answer has no verified quote, one repair call; the repaired reply is kept
    only if more follow-up answers get verified quotes (the code check itself is unchanged)."""
    def bad(r):
        v = V5.check(r, view, cand, answers)
        return [i for i, a in enumerate(v['answers']) if not a['quotes_verified']]
    first = bad(reply)
    if not first:
        return reply
    payload = dict(json.loads(user), repair_quotes=QUOTE_REPAIR_NOTE, bad_answer_indexes=first, last_reply=reply)
    fixed = llm('judge_gen_fix_quotes', V5.JUDGE_SYSTEM, json.dumps(payload, ensure_ascii=False), V5.JUDGE_SCHEMA)
    after = bad(fixed) if isinstance(fixed, dict) else first
    keep = isinstance(fixed, dict) and len(after) < len(first)
    out = dict(fixed if keep else reply)
    out['_quote_repair'] = dict(bad_before=first, bad_after=after, kept=keep)
    return out


def check(reply, view, cand, answers, profile):
    """Code checks of the judge reply; returns the checked verdict (fields 'unverified' when a quote fails)."""
    if profile.diagnostic_v5:
        from .diagnostic_v5 import check as v5_check
        return v5_check(reply, view, cand, answers)
    from . import method as H
    fam, target = cand['family'], cand.get('target', '')
    top5 = {p['chunk_id']: p['text'] for p in view['top5']}
    top = {p['chunk_id']: p['text'] for p in view['top8']}
    by_index = {a.get('index'): a for a in reply.get('answers') or [] if isinstance(a.get('index'), int)}
    # passages
    named = [c for c in H.chunk_ids(reply.get('passage_chunk_id')) if c in top5]
    passages = reply.get('passages_state', 'no')
    if passages == 'yes' and not (named and H.multi_chunk_quote(reply.get('passage_quote'), [top5[c] for c in named])):
        passages = 'unverified'
    docs = ' '.join(H.document_text(c, top, profile.doc_of) for c in named)
    out_answers = []
    for i, a in enumerate(answers):
        v = by_index.get(i, {})
        quote = v.get('text_quote') or ''
        quoted = H.quote_in(quote, a['answer'])
        gives = v.get('gives_target', 'no') if fam != 'NEED_ALIGNMENT' else 'n/a'
        if gives == 'yes' and not (quoted and H.anchored(target, a['question'],
                                                         ' '.join([a['answer'], quote, reply.get('passage_quote') or '', docs]))):
            gives = 'unverified'
        need = v.get('addresses_need', 'no') if fam == 'NEED_ALIGNMENT' else 'n/a'
        if need == 'yes' and not quoted:
            need = 'unverified'
        out_answers.append(dict(way=a['way'], gives_target=gives, addresses_need=need,
                                text_quote=quote if quoted else ''))
    relation, original_quote = 'n/a', ''
    if fam == 'CLAIM_SOURCING':
        relation = reply.get('original_relation', 'not_comparable')
        if relation in ('same', 'different'):
            if H.quote_in(reply.get('original_quote'), view['answer']) and \
                    any(a['gives_target'] == 'yes' for a in out_answers):
                original_quote = reply['original_quote']
            else:
                relation = 'unverified'
        elif relation == 'n/a':
            relation = 'not_comparable'
    elif fam == 'NEED_ALIGNMENT' and profile.need_check:   # v2: what the original answer responds with, quote-checked
        if quote_or_whole(reply.get('original_quote'), view['answer']):
            original_quote = reply['original_quote']
    original_need = reply.get('original_addresses_need', 'n/a') if fam == 'NEED_ALIGNMENT' else 'n/a'
    found = any(a['addresses_need' if fam == 'NEED_ALIGNMENT' else 'gives_target'] == 'yes' for a in out_answers)
    return dict(found=found, answers=out_answers, passages_state=passages,
                passage_chunk_id=','.join(named) if passages == 'yes' else '',
                passage_quote=reply.get('passage_quote', '') if passages == 'yes' else '',
                original_relation=relation, original_quote=original_quote,
                original_addresses_need=original_need,
                need_reason=reply.get('need_reason', '') if fam == 'NEED_ALIGNMENT' else '')


def quote_or_whole(quote, text):
    """method.quote_in, or the quote is the whole text (short texts like 'Yes.' or 'OK' are below QUOTE_MIN_CHARS)."""
    from . import method as H
    q = H.norm_loose(quote)
    return bool(q) and (H.quote_in(quote, text) or q == H.norm_loose(text))


ACT_TEXT = {'ask': 'an information request', 'acknowledge': 'an acknowledgment', 'correct': 'a correction',
            'challenge': 'a challenge to an earlier answer', 'comment': 'a comment'}


_GIVE = {'yes': 'gives it', 'partly': 'gives only part of it', 'no': 'does not give it',
         'unverified': 'does not give it in a verifiable way', 'n/a': ''}
_WAY = {'without_conversation': 'asked without the earlier conversation',
        'in_conversation': 'asked inside the original conversation'}


def finding(cand, verdict):
    """Neutral one-paragraph finding for the classifier and for QG's already_asked (no label names)."""
    if verdict.get('policy') == 'mtrag_gen_v5':
        from .diagnostic_v5 import finding as v5_finding
        return v5_finding(cand, verdict)
    if verdict.get('error'):
        return 'The probe could not be run; no finding.'
    fam = cand['family']
    parts = ['Asked over the same 5 passages the generator originally received.']
    if fam == 'NEED_ALIGNMENT':
        parts.append(f"User need as written by the diagnostic step: \"{cand.get('need', '')}\".")
        for a in verdict['answers']:
            said = {'yes': 'responds to this need', 'no': 'does not respond to this need',
                    'unverified': 'responds to it only by the judge\'s reading (quote not verified)'}.get(a['addresses_need'], '')
            parts.append(f"Follow-up {_WAY[a['way']]}: the answer {said}" +
                         (f" (\"{a['text_quote']}\")." if a['text_quote'] else '.'))
        orig = verdict.get('original_addresses_need')
        if orig in ('yes', 'no'):
            parts.append(f"Judge's reading of the ORIGINAL answer: it {'responds' if orig == 'yes' else 'does not respond'}"
                         f" to this need ({verdict.get('need_reason', '').strip()}); not quote-checked.")
    else:
        target = cand.get('target', '')
        for a in verdict['answers']:
            parts.append(f"Follow-up {_WAY[a['way']]}: the answer {_GIVE.get(a['gives_target'], '')} (\"{target}\")" +
                         (f": \"{a['text_quote']}\"." if a['text_quote'] else '.'))
        if fam == 'CLAIM_SOURCING':
            rel = verdict['original_relation']
            if rel in ('same', 'different'):
                parts.append(f"Compared with the original answer (\"{verdict['original_quote']}\"): "
                             f"{'the same information' if rel == 'same' else 'DIFFERENT information'}.")
            else:
                parts.append('Not comparable with the original answer (the follow-up answer does not give it, or the '
                             'comparison could not be verified).')
    ps = verdict['passages_state']
    if ps == 'yes':
        parts.append(f"The passages state it ({verdict['passage_chunk_id']}: \"{verdict['passage_quote']}\").")
    elif ps == 'no':
        parts.append("Judge's reading: none of the 5 passages states it (absence is not quote-checked).")
    else:
        parts.append('Whether the passages state it could not be verified.')
    return ' '.join(parts)


def finding_need_v2(cand, verdict):
    """mtrag_gen_v2 need check: 'what the user asks / what the original answer responds with', each with a verbatim
    quote, then what the follow-ups did. No label names, no probabilities, no instruction."""
    if verdict.get('policy') == 'mtrag_gen_v5':
        from .diagnostic_v5 import finding as v5_finding
        return v5_finding(cand, verdict)
    if verdict.get('error'):
        return 'The probe could not be run; no finding.'
    act = cand.get('act')
    parts = ['Asked over the same 5 passages the generator originally received.'] + (
        [f"The user's message is {ACT_TEXT.get(act, act)}" +
         (' (the follow-up keeps that act).' if act != 'ask' else '.')] if act else []) + [
             f"What the user asks in this turn (written out from the user's words \"{cand['need_quote']}\"): "
             f"\"{cand['need']}\"."]
    oq = verdict.get('original_quote')
    parts.append(f"What the original answer responds with: \"{oq}\"." if oq else
                 'What the original answer responds with could not be quoted.')
    orig = verdict.get('original_addresses_need')
    if orig in ('yes', 'no'):
        parts.append(f"Judge's reading: the original answer {'responds' if orig == 'yes' else 'does not respond'} to "
                     f"this need ({verdict.get('need_reason', '').strip()}); not quote-checked.")
    same = cand['action'] == PAIR
    for a in verdict['answers']:
        said = {'yes': 'responds to this need', 'no': 'does not respond to this need',
                'unverified': "responds to it only by the judge's reading (quote not verified)"}.get(a['addresses_need'], '')
        parts.append(f"Follow-up {_WAY[a['way']]}" + (' (same question text)' if same else '') +
                     f": the answer {said}" + (f" (\"{a['text_quote']}\")." if a['text_quote'] else '.'))
    return ' '.join(parts)
