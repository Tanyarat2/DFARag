"""mtrag_gen_v9 (2026-12-12, user "do that pls"): v8 + WHICH claims are asked about. Question text, need check, judge and
evidence format are the v8 ones.
Why (saved run raptor_n_gen_v8_r1, 23 turns): 55 of 135 original claims had no verified passage quote, only 14 of those
were asked about, 25 asked claims did have one, and 9 turns asked about no claim (mostly because no label was uncertain).
One more case (401(k) "mid-year") showed a claim linked to a passage that never states the condition the user asked about.
  1. hypotheses: each claim also gets is_central, top5_support (full / partial / none) and condition_quote = words of the
     user's message or of the claim that limit it and that no passage states.
  2. code turns this into suspects (`suspects`): what can be checked is checked (quote in passage, passage was given to
     the generator, condition really in the message/claim and really absent from the five passages).
  3. loop (method.py): suspects are asked first, at most config.V9_MAX_SUSPECT_CHECKS, whatever the label probabilities
     or the expected information gain. Afterwards the v8 loop continues. The 6-question ceiling is unchanged.
A suspect is a reason to ASK, not a finding that the claim is wrong.
Gold-free. Designed on Raptor (development set) after reading its labels for one case: disclose.
"""
from copy import deepcopy
import json

from . import config as C

HYP_NOTE = '''
[B2 diagnostic v9]
For each claim also judge its support in the passages the answer generator received (generator_saw = true):
  is_central       true when the claim directly answers what the user asks in this turn; false for side advice, background
                   or examples. If the answer gives a direct answer ("Yes, you can ..."), that claim comes first.
  top5_support     "full": these passages state the WHOLE claim, with every condition in it; "partial": they state only
                   a more general, weaker or related point; "none": they do not state it. Being true, plausible or
                   implied is not support. Do not join separate passages to reach a claim none of them states.
  condition_quote  the shortest exact words of the user's current message or of answer_quote that limit the claim (a
                   time, amount, place, group, name, "always", "only", "without a fee") and that these passages do NOT
                   state for it; "" if there are none. Copy them verbatim.
Example: the user asks "Can I renew a library card online?", the answer says "Yes", and the passages only say that cards
can be renewed. The claim is central, top5_support is "partial" and condition_quote is "online".
'''

CAND_NOTE = '''
[B2 diagnostic v9]
check_first, when given, lists claims of the original answer whose support is doubtful, most important first. Propose
at least one CLAIM_SOURCING candidate for EVERY listed claim (target_ref = its id) before anything else; candidates for
other targets are used only after these. When condition_quote is given, the question must test exactly that condition
and target must name it. Do not repeat the user's message: ask for the rule or fact behind it, openly. Example for the
condition "online": "In which ways can a library card be renewed?", not "Can I renew my library card online?".
Doubtful does not mean wrong: do not say or suggest in the question that the answer is wrong.
'''

NOT_FIRST = 'v9: not about a check_first claim (asked later if questions are left)'
FALLBACK_LABELS = ('E10', 'E13')   # labels a claim check can inform, offered when no label is uncertain
REASONS = ('condition_not_in_passages', 'no_support', 'partial_support', 'quote_not_verified')   # strongest first


def hyp_schema(base):
    from .diagnostic_v5 import _extend
    out = deepcopy(base)
    out['properties']['claims']['items'] = _extend(out['properties']['claims']['items'], {
        'is_central': {'type': 'boolean'}, 'top5_support': {'type': 'string', 'enum': ['full', 'partial', 'none']},
        'condition_quote': {'type': 'string'}})
    return out


def contains(words, text):
    """The words appear in the text as whole words (case and punctuation ignored)."""
    from .method import norm_loose
    w = norm_loose(words)
    return bool(w) and f' {w} ' in f' {norm_loose(text)} '


def suspects(hyp, view):
    """Claims worth checking, most important first: [dict(ref, reasons, central, condition, focus_key)]. A claim without
    a verified answer span is left out (v5 cannot bind a question to it)."""
    from .diagnostic_v5 import norm
    top5 = {p['chunk_id']: p['text'] for p in view['top5']}
    out = []
    for i, c in enumerate(hyp.get('claims', []), 1):
        if not c.get('answer_quote_verified'):
            continue
        cond = (c.get('condition_quote') or '').strip()
        real = bool(cond) and (contains(cond, view['question']) or contains(cond, c.get('answer_quote')))
        absent = real and not any(contains(cond, t) for t in top5.values())
        c['condition_verified'] = absent   # shown to the candidates call and kept in decision.json
        reasons = []
        if absent:
            reasons.append('condition_not_in_passages')
        if c.get('top5_support') == 'none' or c.get('source_chunk_id') not in top5:
            reasons.append('no_support')
        elif c.get('top5_support') == 'partial':
            reasons.append('partial_support')
        elif not c.get('quote_verified'):
            reasons.append('quote_not_verified')
        if reasons:
            out.append(dict(ref=f'C{i}', reasons=reasons, central=bool(c.get('is_central')),
                            condition=cond if absent else '', focus_key=norm(c.get('focus_key'))))
    return sorted(out, key=lambda s: (not s['central'], REASONS.index(s['reasons'][0]), int(s['ref'][1:])))


def pending(found, rounds):
    """Suspects still to ask: not asked, no asked question on the same focus, and the limit not reached."""
    if sum(bool(r.get('suspect')) for r in rounds) >= C.V9_MAX_SUSPECT_CHECKS:
        return []
    refs, focus = {r['target_ref'] for r in rounds}, {r.get('focus_key') for r in rounds if r.get('focus_key')}
    return [s for s in found if s['ref'] not in refs and s['focus_key'] and s['focus_key'] not in focus]


def eligible(pool, waiting):
    """Candidates about a waiting suspect, in suspect order, then by expected information gain."""
    rank = {s['ref']: i for i, s in enumerate(waiting)}
    ok = [c for c in pool if c['family'] == 'CLAIM_SOURCING' and c.get('target_ref') in rank]
    return sorted(ok, key=lambda c: (rank[c['target_ref']], -(c.get('eig') or 0)))


def cand_user(user, waiting, unsure):
    """The v8 candidates input + check_first (and the labels that may be named when none is uncertain)."""
    data = json.loads(user)
    data['uncertain_labels'] = unsure
    data['check_first'] = [dict(id=s['ref'], condition_quote=s['condition'], reasons=s['reasons']) for s in waiting]
    return json.dumps(data, ensure_ascii=False)


def finding_note(suspect):
    """Added to the round's finding only for a condition that code checked. Text presence only, no judgment."""
    if not suspect or not suspect['condition']:
        return ''
    return (f" Condition checked: \"{suspect['condition']}\". These exact words do not occur in the five original passages "
            '(text search only; a passage may state the same thing in other words).')
