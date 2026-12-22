"""mtrag_gen_v8 (2026-12-12, after v7 failed the preset check 5; see V7_QUALITY_RESULT.md): v7 + question text only.
  1. A question that points at "the passage(s)" / "the source" is rejected by code; the reject reason goes to the
     normal retry call. The v5 note allowed this wording ("Source checks may refer to passages"); it is withdrawn here.
  2. The need question may take from the conversation only what is needed to understand the user's message.
Designed from v6/v7 question texts on Raptor (the development set). No gold field, human label or classifier change.
"""
import re

CAND_NOTE = '''
[B2 diagnostic v8]
This replaces the v5 permission to refer to passages. Never mention the passages, source, text, excerpt, material,
guidance or document in question. Ask about the SUBJECT itself, with the conditions needed to understand it. The
system answers from its passages anyway, and whether a passage supports the point is judged separately.
Wrong: "What do the mortgage passages say about unpaid credit-card balances when applying for a mortgage?"
Right: "How do unpaid credit-card balances affect a mortgage application?"
Wrong: "What utilization threshold does the source give?"  Right: "Above what credit utilization does a score drop?"
A question that mentions the passages is discarded. Keep the question open: do not put the expected answer in it.
'''

NEED_NOTE = '''
[B2 diagnostic v8]
Take from the earlier conversation ONLY what is needed to understand the current message (what "it", "those" or a
fragment refers to, or a condition the user set that still applies). Do not add another question, an optional detail
or an earlier topic that the user did not ask about now.
Example: after a talk about a car loan, "what factors matter most for a credit score?" -> "What factors matter most for
a credit score?", without adding the car loan.
A challenge keeps the user's own point: do not add a conclusion of yours (such as "explain the contradiction").
'''

REASON = 'v8: question points at the passages or the source; ask about the subject itself'
_NOUN = r'(?:sources?|texts?|materials?|guidance|documents?|excerpts?|contexts?|articles?)'
_SAY = (r'(?:say|state|give|describe|recommend|report|mention|name|identify|attribute|associate|provide|assign|suggest|'
        r'indicate|explain|list|note|claim)s?')
_POINTS = re.compile('|'.join((
    r'\bpassages?\b',
    rf'\baccording to (?:the|these|this|those|that)\s+(?:[\w-]+\s+){{0,3}}{_NOUN}\b',
    rf'\b(?:provided|supplied|given|retrieved|original)\s+{_NOUN}\b',
    rf'\b(?:do|does|did)\s+(?:the|these|this|those|that)\s+(?:[\w-]+\s+){{0,3}}{_NOUN}\s+(?:\w+ly\s+)?{_SAY}\b',
    rf'\b(?:the|these|this|those|that)\s+(?:[\w-]+\s+){{0,3}}{_NOUN}\s+(?:\w+ly\s+)?{_SAY}\b',
    r'\bthe (?:described|mentioned|stated) (?:strategy|approach|method)\b')), re.I)


def points_at_passages(question, view=None):
    """True when the question refers to the RAG's texts. Wording the user used in the conversation is ordinary."""
    said = ' '.join([view['question']] + [m['content'] for m in view.get('history') or [] if m['role'] == 'user']).lower() \
        if view else ''
    return any(m.group(0).lower() not in said for m in _POINTS.finditer(question or ''))


def reject(cand, view):
    return REASON if points_at_passages(cand.get('question'), view) else None
