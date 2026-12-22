"""mtrag_gen_v11 (2026-12-16, user "ok do step 1-3 of v11"): v10 + the need question keeps the user's names and the
context the conversation fixes.

Why (development analysis on the 110 used turns, labels opened earlier; see scope_question/../name_check RESULT in
archive/question_generation_unused_20261214/b2_hypothesis_probe/name_check/RESULT.md and
result/multi_turn/b2/entity_scope_audit_20261213/): in 2 of the 8 clear target shifts the saved v8 need question
dropped the context the conversation fixes: HippoRag C97 "data volume" -> "What data volume is required?" (the talk was
about annotation agreement), Vector C12 "How to create a user ID?" -> "How do I create a user ID?" (the talk was about
finding conversations). Both are short messages whose need question adds no word from the earlier conversation.

What v11 does (code first, one extra call only when code finds a problem):
  1. Code check of the drafted need question (no call):
     - names: every name / acronym / number in the user's current message must be in the question;
     - context: on a turn with an earlier conversation, a SHORT message (<= CONTEXT_MAX_WORDS words) or one with a
       referring word (it, that, there ...) whose question adds no word from the earlier conversation.
  2. Only if the check finds a problem: ONE answer-blind call (stage 'need_context', NEED_CONTEXT_SYSTEM) sees the
     earlier conversation in full, the current message and the draft, and says whether the message depends on the
     conversation; if so it gives an exact quote from the conversation and a revised question.
  3. Code accepts the revision only if: the quote is in the earlier conversation, the question uses a content word of
     the quote that is not in the message, every name of the message is kept, no label word, no "the passages"
     wording (v8 rule), no question back to the user (v10 rule). Else the draft is kept. Every step is recorded in
     need_check['v11'].
Turns where the check finds nothing make no extra call and run exactly as v10 (same prompts, same calls).
No gold field, label, rewritten query or system answer is read here.
"""
import json
import re

CONTEXT_MAX_WORDS = 8
STOP = set('''a an the of to in on for and or is are was were be been do does did i you my me we us it its this that
these those what how why when where which who whom can could should would will shall may might must with about as at by
from if not no yes there here they them their your our any some much many more most also just so than then too very
please tell explain give get got need want like have has had'''.split())
REFERRING = re.compile(r"\b(it|its|this|that|these|those|they|them|there|here|one|ones|same|former|latter|above)\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")
_NUMBER = re.compile(r"\b\d[\d,.]*(?:[kKmM]\b)?%?")


def words(text):
    return [w.lower().strip("'-") for w in _WORD.findall(text or '') if w.lower() not in STOP]


def names(message):
    """Names the user typed: capitalised words that do not start a sentence, all-caps acronyms (>= 2 letters) and
    numbers. 'I' and sentence-first words are not names (sentence-first words are only kept when all caps)."""
    out, start = [], True
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9'\-]*|\d[\d,.]*(?:[kKmM]\b)?%?|[.?!]", message or ''):
        if tok in '.?!':
            start = True
            continue
        if tok[0].isdigit():
            out.append(tok.rstrip('.,'))
        elif len(tok) >= 2 and tok.isupper():
            out.append(tok)
        elif len(tok) >= 2 and tok[0].isupper() and not start:   # single capitals ('I', '50K') are not names
            out.append(tok)
        start = False
    seen = []
    for n in out:
        if n.lower() not in [s.lower() for s in seen]:
            seen.append(n)
    return seen


def _num(text):
    """'1,000' / '1000.00' / '$1000' -> '1000' (same value, other spelling)."""
    t = text.replace(',', '').rstrip('%').rstrip('.')
    mult = {'k': 1000, 'm': 1000000}.get(t[-1:].lower())
    if mult and re.fullmatch(r'\d{1,3}(?:\.\d+)?[kKmM]', t):   # '50K'; not '401k' (a plan name, pilot bug)
        try:
            return str(int(float(t[:-1]) * mult))
        except ValueError:
            return t
    return t.split('.')[0] if re.fullmatch(r'\d+\.0*', t) else t


def missing_names(message, question):
    """Names of the message not in the question (a plural 's' may be dropped: 'APIs' is kept by 'API'; a number may
    be written with or without thousands separators or '.00')."""
    q = (question or '').lower()
    nums = {_num(n) for n in _NUMBER.findall(question or '')}
    def kept(n):
        if n[0].isdigit():
            return _num(n) in nums
        return n.lower() in q or (n.endswith('s') and n[:-1].lower() in q)
    return [n for n in names(message) if not kept(n)]


def history_text(view):
    return ' '.join(m['content'] for m in view.get('history') or [])


def context_problem(view, question):
    """True when a turn with an earlier conversation has a short or referring message and the question adds no word
    from that conversation."""
    if not view.get('history'):
        return False
    msg = view['question']
    if len(msg.split()) > CONTEXT_MAX_WORDS and not REFERRING.search(msg):
        return False
    added = set(words(question)) - set(words(msg))
    hist = set(words(history_text(view)))
    return not (added & hist)


def problems(view, question):
    """The code check (no call). Returns {} when the draft passes."""
    out = {}
    miss = missing_names(view['question'], question)
    if miss:
        out['missing_names'] = miss
    if context_problem(view, question):
        out['context_not_carried'] = True
    return out


NEED_CONTEXT_SYSTEM = '''You check one follow-up question before it is sent to a question-answering system. The
question was written from a user's message to restate what the user needs. The system will get the question WITHOUT
the earlier conversation, so the question must stand on its own. You get the earlier conversation in full, the user's
current message, the drafted need and question, and what a code check found. You do NOT get the system's answer.

Decide:
  depends_on_conversation  "yes" when the current message can only be understood with something the earlier
                           conversation fixes (the product, service, place, person, task or setting the user is talking
                           about, or what "it" / "that" / a fragment refers to); "no" when the message is complete on
                           its own (e.g. a general definition question that does not need the earlier topic).
  context_quote            for "yes": the exact words from the earlier conversation (copied, 3 to 25 words) that fix
                           it; for "no": "".
  need                     the user's need in one sentence (for "no": the drafted need unchanged).
  question                 for "yes": the drafted question with that context added, so it stands on its own; for "no":
                           the drafted question unchanged except for any missing name (see below).
Rules:
- Keep every name, product, acronym and number of the user's message exactly as the user wrote it, even if it looks
  misspelled or different from the earlier conversation. Never replace it by another name.
- Add only what is needed to understand the message. Do not add another question, an option, an answer, or a topic
  the user did not ask about now.
- Keep the user's act: a request stays a request, a correction stays a correction with its request, a challenge
  keeps the user's point.
- Ask about the subject itself. Never mention passages, sources, documents or the system's answer. Never ask the
  user what they meant.
'''

NEED_CONTEXT_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['depends_on_conversation', 'context_quote', 'need', 'question'],
    'properties': {'depends_on_conversation': {'type': 'string', 'enum': ['yes', 'no']},
                   'context_quote': {'type': 'string'}, 'need': {'type': 'string'}, 'question': {'type': 'string'}}}


def need_context_user(view, need, question, act, found):
    from . import prompts as P
    return json.dumps({'earlier_conversation': P.full_history(view), 'current_message': view['question'],
                       'drafted_need': need, 'drafted_question': question, 'act': act or '',
                       'code_check': found}, ensure_ascii=False)


def accept(view, reply, found, draft_question):
    """None when the revised question may replace the draft, else the reason it is not used."""
    from . import method as H
    from . import diagnostic_v8 as V8
    from . import diagnostic_v10 as V10
    from .gen_probe import quote_or_whole
    q = (reply.get('question') or '').strip()
    if len(q.split()) < 2:
        return 'no question'
    if missing_names(view['question'], q):
        return 'a name of the user message is still missing'
    if H.LABEL_WORDS.search(q) or H.LABEL_WORDS.search(reply.get('need') or ''):
        return 'label leak'
    if V8.points_at_passages(q, view):
        return 'points at the passages'
    if V10.asks_back(q):
        return 'asks the user back'
    if reply.get('depends_on_conversation') == 'yes':
        quote = (reply.get('context_quote') or '').strip()
        if not any(quote_or_whole(quote, m['content']) for m in view.get('history') or []):
            return 'context quote is not in the earlier conversation'
        if not (set(words(quote)) - set(words(view['question']))) & set(words(q)):
            return 'question does not use the quoted context'
        return None
    if found.get('missing_names') and q != draft_question:
        return None          # "no" + a name put back
    return 'stands alone: draft kept'


def revise(view, llm, need, question, act):
    """Returns (need, question, record). No call when the code check finds nothing."""
    found = problems(view, question)
    rec = dict(check=found or 'ok', called=False)
    if not found:
        return need, question, rec
    reply = llm('need_context', NEED_CONTEXT_SYSTEM, need_context_user(view, need, question, act, found),
                NEED_CONTEXT_SCHEMA)
    reason = accept(view, reply, found, question)
    rec.update(called=True, depends=reply.get('depends_on_conversation'), context_quote=reply.get('context_quote', ''),
               proposed_question=reply.get('question', ''), proposed_need=reply.get('need', ''),
               used=reason is None, reason=reason, draft_question=question, draft_need=need)
    if reason is None:
        return (reply.get('need') or need).strip(), reply['question'].strip(), rec
    return need, question, rec


def fake_reply(user):
    """Dry-run reply: depends on the conversation, quotes the first 6 words of the last earlier user message."""
    d = json.loads(user)
    users = [m['content'] for m in d['earlier_conversation'] if m['role'] == 'user']
    quote = ' '.join((users[-1] if users else '').split()[:6])
    q = d['drafted_question']
    if quote:
        q = f"{q.rstrip('?.')} (in the context of: {quote})?"
    return dict(depends_on_conversation='yes' if quote else 'no', context_quote=quote, need=d['drafted_need'],
                question=q)
