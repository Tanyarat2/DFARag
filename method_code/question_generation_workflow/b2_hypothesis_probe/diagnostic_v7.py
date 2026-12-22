"""mtrag_gen_v7 (2026-12-12, after reading the v6 questions; a pasted review was checked point by point).

Two INDEPENDENT changes, so their effects can be measured apart:
  1. question text (profile flag clean_questions): internal ids (C3, R1) never reach the RAG, the id stays in
     target_ref for the claim binding and the judge; a user who wants information gets a clear question, every other
     act (acknowledge / challenge / correct / comment) keeps its act.
  2. evidence filter (lean_mtrag.py --evidence v7, offline): which 'unknown' rounds MESEC reads. It needs only the
     saved decision.json, so it also runs on saved v5/v6 runs. Nothing is removed from the run folder; the report
     file lists every unknown round with sent / not sent and the reason.
Design note: the changes were written after reading v6 QUESTIONS and probe outcomes on Raptor and on the 12
non-Raptor test cases (test_set_16). No gold field, human label or classifier change.
"""
import re

CAND_NOTE = '''
[B2 diagnostic v7]
Ids such as C3 or R1 are internal. Write them ONLY in target_ref. The question is read by a system that has never
seen your lists: name the claim's subject in plain words instead ("For claim C3, what problems ..." is wrong; "What
problems can performance-based pay create ..." is right). The question must be understandable on its own.
'''

NEED_NOTE = '''
[B2 diagnostic v7]
Choose act and the form of question by what the user WANTS, not by whether the message has a question mark.
- The user wants information, even if the message is a statement, a fragment or a complaint of not understanding:
  question is a clear question or request that keeps the user's topic, conditions and level. Example: "weak
  understanding metrics" -> "Can you explain metrics simply? I have a weak understanding of them."
- The user corrects or narrows an earlier request and still wants it answered: keep the correction AND state the
  request it applies to. Example: "I meant the wild species" -> "I meant the wild species, not the domestic one.
  Where does the wild species sleep?"
- The user only acknowledges, thanks, comments or challenges an earlier answer: keep that act as it is. Do not turn
  "OK" into a new question, and do not weaken a challenge into a neutral question.
'''

_ID = r'[RC][1-9]\d?'
_IDS = rf'{_ID}(?:\s*(?:,|and|or|&)\s*{_ID})*'
_LEAD = re.compile(rf'^\s*(?:for|regarding|about|concerning|on|under|in|to (?:check|test|verify))\s+(?:the\s+)?'
                   rf'(?:original\s+)?(?:(?:claim|requirement|target)s?\s+)?{_IDS}\s*[,:]\s*', re.I)
_TAG = re.compile(rf'^\s*[\[(]?{_ID}[\])]?\s*[:\-]\s*|\s*[\[(]\s*(?:(?:claim|requirement)\s+)?{_IDS}\s*[\])]', re.I)
_ANY = re.compile(rf'\b{_ID}\b')


def clean_question(cand, refs, view):
    """Take internal ids out of cand['question'] (the original wording is kept in question_as_proposed). Returns a
    reject reason or None: an id that cannot be cut out cleanly, or that is not the candidate's own target, rejects the
    question. A C-/R-word that occurs in the conversation, answer or passages (e.g. 'C4 plants') is ordinary text."""
    texts = [view['question'], view['answer']] + [m['content'] for m in view.get('history') or []] + \
        [p['text'] for p in view['top5']]
    ordinary = {w for t in texts for w in _ANY.findall(t or '')}
    question = cand.get('question') or ''
    named = {w for w in _ANY.findall(question) if w in refs and w not in ordinary}
    if not named:
        return None
    if named != {(cand.get('target_ref') or '').strip()}:
        return 'v7: question names an internal id that is not its target'
    text = _TAG.sub('', _LEAD.sub('', question)).strip()
    if named & set(_ANY.findall(text)):
        return 'v7: internal id inside the question'
    cand.update(question_as_proposed=question, question=text[:1].upper() + text[1:])
    return None


def statement_form(record):
    """Audit flag only: the act is 'ask' but the question has no question mark and no request verb."""
    q = (record.get('question') or '').strip()
    return record.get('act') == 'ask' and '?' not in q and not re.search(
        r'\b(please|explain|describe|tell|give|list|show|compare|clarify|summarize|help|want|need|like)\b', q, re.I)


# ---------------------------------------------------------------- evidence filter

def evidence_decision(r):
    """One saved round -> what MESEC may read. Three separate judgments instead of the single word 'unknown':
    answers_question, claim_comparable, passages_support. Found / not_found rounds are sent exactly as before."""
    v = (r.get('verdicts') or [{}])[0]
    fam, answers = r['family'], v.get('answers') or []
    key = 'addresses_need' if fam == 'NEED_ALIGNMENT' else 'gives_target'
    out = dict(outcome=r['outcome'], answers_question=[a.get(key) for a in answers],
               claim_comparable='n/a' if fam != 'CLAIM_SOURCING' else
               'binding_failed' if v.get('alignment_errors') else
               'yes' if v.get('original_relation') in ('same', 'different') else
               'no' if v.get('original_relation') == 'not_comparable' else 'unverified',
               passages_support=v.get('passages_state'))

    def done(send, kind, reason):
        return dict(out, send=send, kind=kind, reason=reason)
    if r['outcome'] != 'unknown':
        return done(True, 'as_judged', 'outcome is ' + r['outcome'])
    if v.get('policy') != 'mtrag_gen_v5':
        raise ValueError('evidence filter v7 needs a v5+ verdict')
    if fam == 'NEED_ALIGNMENT':   # judged on its own fields; no claim is involved
        if v.get('consistency_errors'):
            return done(False, 'not_sent', 'equivalent responses were judged differently')
        if any(a.get('addresses_need') in ('yes', 'no') for a in answers):
            return done(True, 'need_one_half', 'one half of the pair is verified')
        return done(False, 'not_sent', 'no verified judgment of the need')
    if out['claim_comparable'] == 'binding_failed':
        return done(False, 'not_sent', 'the judged text is not bound to the original claim')
    verified = [a for a in answers if a.get('quotes_verified') and a.get('text_quotes')
                and a.get('gives_target') in ('yes', 'partly')]
    if not verified:
        return done(False, 'not_sent', 'no verified follow-up answer')
    if fam == 'REQUIREMENT_COVERAGE':
        return done(True, 'partial_coverage', 'verified partial answer')
    if out['claim_comparable'] == 'yes':
        return done(True, 'partial_comparison', 'partial answer, comparable with the original claim')
    if out['claim_comparable'] == 'no' and v.get('passages_state') == 'no' and v.get('original_quotes'):
        return done(True, 'recheck_hint', 'not comparable, but no support was found in the original passages')
    return done(False, 'not_sent', 'the follow-up answer is not about the same claim')


def hint_finding(r):
    """Text of a recheck_hint: a pointer to check, not a finding about the original answer. No label names. The user's
    own words are named because a correction turn can state the point itself (Raptor e786...#2: 'no longer in
    recession' is the user's premise)."""
    v = r['verdicts'][0]
    parts = [f"Hint to recheck, not a finding. Point checked: {r.get('target', '')}."]
    parts += [f'Original answer excerpt: "{q}".' for q in v['original_quotes']]
    for a in v['answers']:
        parts += [f'Follow-up excerpt (same five passages): "{q}".' for q in a['text_quotes']]
    parts.append('A judge found no support for this point in the five original passages; that reading was not verified '
                 'and the follow-up answer is not a comparison with the original answer. Before using this, read the '
                 'original passages, the earlier conversation and the user\'s own words: the point may be stated there. '
                 'A point stated by the user is the user\'s premise, not a confirmed fact: check whether the original '
                 'answer only answers under that premise or adds an assertion of its own. Missing passage support '
                 'alone does not settle what is wrong with the original answer. '
                 'Quotes are checked for text presence only.')
    from .diagnostic_v9 import finding_note   # '' for every run before v9 (no 'suspect' in the round)
    return ' '.join(parts) + finding_note(r.get('suspect'))
