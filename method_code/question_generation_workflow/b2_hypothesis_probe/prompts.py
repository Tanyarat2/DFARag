"""Gold-free prompts for B2-H, the user's hypothesis-driven dynamic follow-up method (B2_method_with_references.md,
2026-12-05). The model sees only: the original question, the original answer, the top 8 (marking the generator's
top 5) and the RAG's own answers to the follow-ups. Never gold, source documents, labels or another method's output.

Calls per case: 1 hypotheses call; candidates calls (every round in mode "every"; in mode "reuse", the default, only
when no earlier candidate passes the filter or the last outcome surprised the prediction; + 1 retry call when every new
candidate was filtered out); + 1 judge call per round when the RAG returned something to judge.
Every number in the prompt text comes from config.py. The judge prompt is the v8 judge (prompts_v8.JUDGE_SYSTEM): a found outcome needs verbatim quotes.
"""
import json

from . import config as C
from .profiles import ALL_LABELS, BASE_FAMILIES, DRAGONBALL, HISTORY_FAMILY
from b2_label_pair_probe.prompts_v5 import SHARED, _obj, response_format  # noqa: F401
from b2_label_pair_probe.prompts_v8 import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_user  # noqa: F401

# Labels a follow-up question can inform without gold (E7/E8 need gold document counts, E9 verified answerability,
# E11 the model's internal knowledge: not targeted, see the method file).
# The module constants below are the Dragon Ball profile; other datasets use the *_for(profile) builders (profiles.py).
LABELS = ALL_LABELS
FAMILIES = BASE_FAMILIES
ACTIONS = ('search', 'generator_top5')

_LABEL_GUIDE = '''Failure labels (what each would mean for THIS answer; judge only from the texts given):
  E1  Overchunking: a needed fact is cut off from its entity/date because chunks are too small
  E2  Underchunking: a chunk mixes several topics and dilutes the needed fact
  E3  Context mismatch: a chunk boundary separates a fact from the context needed to read it
  E4  Missed retrieval: the collection likely holds the needed fact, but the top 8 do not contain it
  E5  Low relevance: the top 8 are only loosely related to what is asked
  E6  Semantic drift: the top 8 match words but a different entity, time, relation or meaning
  E10 Fabricated content: the answer states something no passage supports
  E12 Incomplete answer: a passage the generator saw gives a requested part, but the answer leaves it out
  E13 Misinterpretation: the answer misreads a passage it used (wrong entity, value, relation)
  E14 Contextual misalignment: the answer addresses a different need than the question asks
  E15 Chronological inconsistency: wrong order, date or time relation
  E16 Numerical error: wrong number, amount or calculation'''
_E14_HISTORY = ' (in a conversation: also ignoring an earlier\n      constraint of the user, or what the question refers to in the earlier conversation)'


def _k(text, profile):
    """'top 8' / 'top-8' / 'top8' wording -> the profile's retrieved-list size (no change for Dragon Ball)."""
    k = str(profile.retrieve_k)
    return text.replace('top 8', 'top ' + k).replace('top-8', 'top-' + k).replace('top8', profile.list_key)


_E14_GEN = ''' (in a conversation: also ignoring an earlier
      constraint of the user or what the turn refers to in the earlier conversation, and answering a turn that is not
      a new information request (an acknowledgment, a comment, a challenge of an earlier answer, a one- or two-word
      follow-up) with a general explanation instead of responding to what the user said)'''


def label_guide(profile=DRAGONBALL):
    lines = _LABEL_GUIDE.split('\n')
    keep = [lines[0]] + [l for l in lines[1:] if l.split()[0] in profile.labels]
    if profile.history:
        extra = _E14_GEN if profile.generation_only else _E14_HISTORY
        keep = [l + extra if l.split()[0] == 'E14' else l for l in keep]
    return _k('\n'.join(keep), profile)


LABEL_GUIDE = label_guide()

_HYP_SYSTEM = SHARED + '''

You get the original question, the system's original answer, and its top 8 retrieved passages (chunk_id, text,
generator_saw = whether the answer generator received it).

1. requirements: each specific piece of information the question asks for (1 to {max_req}), with support_chunk_id =
   the chunk_id of a passage that itself states it ("" if none).
2. claims: the answer split into atomic claims (at most {max_claims}). For each, source_chunk_id = the passage that states it
   ("" if none found) and source_quote = the exact sentence of that passage, copied verbatim ("" if none).
3. probabilities: for EACH label below, your probability (0 to 1) that this failure is present in this answer,
   independently per label (several can be present), with a one-line reason.

'''
_HISTORY_NOTE = '''This question is one turn of a conversation. earlier_conversation gives the earlier messages the answer generator
also received (earlier answers are shortened). The question may refer to them ("it", "that", "the second one", an
earlier constraint): state every requirement with those references written out.

'''


_GEN_NOTE = '''Only failures of the answer GENERATION are assessed here: take the passages as given (retrieval is checked
elsewhere). For E14, first decide what kind of turn this is: a new information request, a follow-up that depends on
the earlier conversation, or a reaction to an earlier answer (acknowledgment, comment, challenge).

'''


def hyp_system(profile=DRAGONBALL):
    text = _k(_HYP_SYSTEM, profile) + (_HISTORY_NOTE if profile.history else '') + \
        (_GEN_NOTE if profile.generation_only else '') + (_HYP_USER_NEED if profile.need_first else '') + \
        label_guide(profile)
    if profile.diagnostic_v5:
        from .diagnostic_v5 import HYP_NOTE
        text += HYP_NOTE
    if profile.system_query:
        text += _SYSTEM_QUERY_NOTE
    if profile.suspects_first:
        from .diagnostic_v9 import HYP_NOTE as HYP_NOTE_V9
        text += HYP_NOTE_V9
    return text.replace('{max_req}', str(C.MAX_REQUIREMENTS)).replace('{max_claims}', str(C.MAX_CLAIMS))


HYP_SYSTEM = hyp_system()

def hyp_schema(profile=DRAGONBALL):
    schema = _hyp_schema(profile.labels)
    if profile.diagnostic_v5:
        from .diagnostic_v5 import hyp_schema as v5_schema
        schema = v5_schema(schema)
    if profile.suspects_first:
        from .diagnostic_v9 import hyp_schema as v9_schema
        schema = v9_schema(schema)
    return schema


def _hyp_schema(labels):
    return _obj({
    'requirements': {'type': 'array', 'items': _obj({'requirement': {'type': 'string'},
                                                     'support_chunk_id': {'type': 'string'}})},
    'claims': {'type': 'array', 'items': _obj({'claim': {'type': 'string'}, 'source_chunk_id': {'type': 'string'},
                                               'source_quote': {'type': 'string'}})},
    'probabilities': {'type': 'array', 'items': _obj({'label': {'type': 'string', 'enum': list(labels)},
                                                      'p': {'type': 'number'}, 'reason': {'type': 'string'}})}})


HYP_SCHEMA = hyp_schema()

_CAND_SYSTEM = SHARED + '''

You plan the next diagnostic follow-up question to ask the SAME RAG system, to find out which failures explain the
original answer. You get the original question, answer and top 8, the requirements and claims found earlier, the
current probability of each label, and the follow-ups already asked with what the system returned.

Propose exactly {n} candidate questions, from these families:
  CHUNK_INTEGRITY       (E1/E2/E3) ask for the context a truncated or mixed chunk seems to lack
  REQUIREMENT_COVERAGE  (E4/E5/E6) ask for one requirement (entity, timeframe, relation, quantity, unit)
  CLAIM_SOURCING        (E10/E13) ask for the fact behind one claim of the answer
  NEED_ALIGNMENT        (E12/E14) ask for exactly the relation the question requests
  TEMPORAL_CHECK        (E15) ask for the dates/order involved
  NUMERIC_CHECK         (E16) ask for the numbers/operands involved
Each candidate is asked to the system in ONE way:
  action "search"          a fresh retrieval over the whole collection (do new passages hold it?)
  action "generator_top5"  the system's generator answers it from the same 5 passages it originally saw
A search keeps only passages that were NOT in the original top 8. So never use "search" for a target marked
evidence_in_top8 = true (a requirement whose supporting passage is in the top 8, or a claim whose source sentence was
found there): it cannot come back found. Ask such a target with "generator_top5" instead.
For each candidate give:
  family, action
  question   one short self-contained question (at most {max_words} words) with the entity names and dates of the original
             question; no label names, no failure words, do not assume the original answer is right or wrong
  target     the specific information the question seeks, in a few words ("found" = the system returns it)
  target_ref what the question is about, as ONE id: a requirement id (R1, R2, ...), a claim id (C1, C2, ...) or a
             top-8 chunk_id; "" only if none fits. Do not propose a candidate with the same family, action and
             target_ref as a question already asked: it was answered already.
  p_found    your probability that the system returns the target
  if_found   ONLY labels listed in uncertain_labels whose probability would change if the system returns the target,
             with the new probability. (The "not found" values are derived by code from p_found and if_found.)
Prefer questions whose outcome would move the uncertain labels most. Do not repeat a question already asked.
If "rejected_last_try" is given, every candidate you proposed last time was rejected by the filter, for the reason
shown with each. Propose new candidates that avoid those reasons (a different target_ref, family or action, or a
question that is not a rewording of an asked question or of the original question).

'''
_FAMILY_LINE = {f: next(l for l in _CAND_SYSTEM.split('\n') if l.startswith('  ' + f + ' ')) for f in BASE_FAMILIES}
_HISTORY_LINE = '''  HISTORY_RESOLUTION    (E6/E13/E14) only when earlier_conversation is not empty: ask the question of this turn as
                        ONE self-contained question, with what it refers to in the earlier conversation written out
                        (names, topic, earlier constraints); shows whether the system finds or answers it when nothing
                        has to be resolved from the conversation'''
_CAND_HISTORY_NOTE = '''This question is one turn of a conversation (earlier_conversation: the earlier messages the generator also got,
earlier answers shortened). Every follow-up is asked WITHOUT the earlier conversation, so write names and topics out
instead of "it" or "that".
'''


_CAND_GEN_HEAD = SHARED + '''

You plan the next diagnostic follow-up question to ask the SAME RAG system, to find out which failures of the answer
GENERATION explain the original answer. You get the original question, answer and top 8, the requirements and claims
found earlier, the current probability of each label, and the follow-ups already asked with what was found.
Every follow-up goes to the system's answer generator with the SAME 5 passages it originally saw (no new retrieval;
retrieval is checked elsewhere). A follow-up can show that a failure is present, and also that it is NOT present.

Propose exactly {n} candidate questions, from these families:
  REQUIREMENT_COVERAGE  (E12) ask for one requirement of this turn that the original answer leaves out or gives only
                        vaguely. The generator gives it, or does not; and the five passages state it, or do not
                        (a requirement the passages do not state is not an incomplete answer).
  CLAIM_SOURCING        (E10/E13/E15/E16) ask for the information behind one claim of the original answer; the
                        follow-up answer is compared with the claim (same / different / not given). For a claim with a
                        number, amount, date or order of events, ask for that number, date or order directly.
  NEED_ALIGNMENT        (E14/E12) ask for what the user really wants in this turn; give "need" = that need written
                        out (what they ask for, or that they acknowledge, comment on or challenge an earlier answer).
Actions:
  "generator_top5"   asked once, WITHOUT the earlier conversation: write the question self-contained, with names and
                     topics written out instead of "it" or "that".
  "generator_pair"   only for NEED_ALIGNMENT, and only when earlier_conversation is not empty (then NEED_ALIGNMENT must
                     use it): asked twice over the same five passages, "question" WITHOUT the conversation
                     (self-contained) and "question_in_conversation" WITH the original conversation, written as the
                     user's next message in it. Counts as two follow-ups.
'''
_CAND_GEN_FIELDS = '''  need       NEED_ALIGNMENT: the user's need in this turn, written out in one sentence; "" for other families
  question_in_conversation   generator_pair: the same need asked as the user's next message in the conversation
             (at most {max_words} words; "it"/"that" allowed); "" otherwise
'''
_CAND_TAIL = _CAND_SYSTEM[_CAND_SYSTEM.index('For each candidate give:'):]   # same rules as the base prompt


_NEED_SEPARATE = '''  (What the user needs in this turn is checked by a separate step; do not ask for it here.)
'''


def _cand_gen(profile, history):
    head = _CAND_GEN_HEAD
    if profile.need_check:   # mtrag_gen_v2: no NEED_ALIGNMENT candidates and no pair (the need check asks the need)
        sep = _NEED_SEPARATE + (_CAND_USER_NEED if profile.need_first else '')   # v4 also shows the fixed need
        head = head[:head.index('  NEED_ALIGNMENT ')] + sep + head[head.index('Actions:'):]
        head = head[:head.index('  "generator_pair"')]
        text = _k(head + _CAND_TAIL, profile) + label_guide(profile)
        return text.replace('{n}', str(C.N_CANDIDATES)).replace('{max_words}', str(C.MAX_QUESTION_WORDS))
    if not history:   # turn without an earlier conversation: no pair action
        head = head[:head.index('  "generator_pair"')]
        head = head.replace(' (what they ask for, or that they acknowledge, comment on or challenge an earlier answer)', '')
    fields = _CAND_GEN_FIELDS if history else _CAND_GEN_FIELDS[:_CAND_GEN_FIELDS.index('  question_in_conversation')]
    tail = _CAND_TAIL.replace('  p_found ', fields + '  p_found ')
    assert tail != _CAND_TAIL
    text = _k(head + tail, profile) + label_guide(profile)
    return text.replace('{n}', str(C.N_CANDIDATES)).replace('{max_words}', str(C.MAX_QUESTION_WORDS))


def cand_system(profile=DRAGONBALL, history=True):
    """history: the turn has an earlier conversation (used by the generation-only profile only)."""
    if profile.generation_only:
        text = _cand_gen(profile, history)
        if profile.diagnostic_v5:
            from .diagnostic_v5 import CAND_NOTE
            text += CAND_NOTE
        if profile.system_query:
            text += _SYSTEM_QUERY_NOTE
        if profile.clean_questions:
            from .diagnostic_v7 import CAND_NOTE as CAND_NOTE_V7
            text += CAND_NOTE_V7
        if profile.plain_questions:
            from .diagnostic_v8 import CAND_NOTE as CAND_NOTE_V8
            text += CAND_NOTE_V8
        if profile.suspects_first:
            from .diagnostic_v9 import CAND_NOTE as CAND_NOTE_V9
            text += CAND_NOTE_V9
        return text
    text = _CAND_SYSTEM
    for f in BASE_FAMILIES:   # family lines the profile does not use are left out
        if f not in profile.families:
            text = text.replace(_FAMILY_LINE[f] + '\n', '')
    if profile.history:
        text = text.replace(_FAMILY_LINE['NUMERIC_CHECK'], _FAMILY_LINE['NUMERIC_CHECK'] + '\n' + _HISTORY_LINE)
        text = text.replace('Each candidate is asked to the system in ONE way:',
                            _CAND_HISTORY_NOTE + 'Each candidate is asked to the system in ONE way:')
    text = _k(text, profile) + label_guide(profile)
    return text.replace('{n}', str(C.N_CANDIDATES)).replace('{max_words}', str(C.MAX_QUESTION_WORDS))


CAND_SYSTEM = cand_system()


GEN_ACTIONS = ('generator_top5', 'generator_pair')   # generation-only profile (profiles.MTRAG_GEN); a pair is asked as
                                                      # generator_top5 + generator_history (the original conversation)


def cand_schema(labels=LABELS, families=FAMILIES, all_labels=LABELS, actions=ACTIONS):
    """if_found may name only the given (currently uncertain) labels; family only the given families."""
    shift = {'type': 'array', 'items': _obj({'label': {'type': 'string', 'enum': list(labels) or list(all_labels)},
                                             'p': {'type': 'number'}})}
    return _obj({'candidates': {'type': 'array', 'items': _obj({
        'family': {'type': 'string', 'enum': list(families)}, 'action': {'type': 'string', 'enum': list(actions)},
        'question': {'type': 'string'}, 'target': {'type': 'string'}, 'target_ref': {'type': 'string'},
        'p_found': {'type': 'number'}, 'if_found': shift})}})


CAND_SCHEMA = cand_schema()


def cand_schema_gen(labels, families, all_labels, actions):
    """Generation-only profile: the base schema + need and question_in_conversation."""
    schema = cand_schema(labels, families, all_labels, actions)
    item = schema['properties']['candidates']['items']
    item['properties'].update(need={'type': 'string'}, question_in_conversation={'type': 'string'})
    item['required'] = list(item['properties'])
    return schema


GEN_JUDGE_SYSTEM = SHARED + '''

You check the answers a RAG system's answer generator gave to diagnostic follow-up questions. Each follow-up was
answered from the SAME five passages the generator originally received (given, with chunk_id). You also get the
original question of this turn, the earlier conversation (earlier answers shortened), the system's original answer,
and what the follow-up looks for:
  family "REQUIREMENT_COVERAGE": target = a piece of information the turn asks for
  family "CLAIM_SOURCING":       target = the information behind one claim of the original answer
  family "NEED_ALIGNMENT":       need = what the user wants in this turn, written out
Fill every field; use "n/a" or "" where a field does not apply.
  answers: one entry per follow-up answer (same index):
    gives_target    yes / partly / no: the answer itself gives the specific target information (the specific value,
                    date, name, count, effect or relation; not only the topic). NEED_ALIGNMENT: "n/a".
    addresses_need  NEED_ALIGNMENT: yes / no: the answer responds to the need as written (a general explanation of the
                    topic that does not respond to it is "no"). Other families: "n/a".
    text_quote      for a "yes": the exact sentence of the answer that gives it or responds to the need, copied
                    verbatim; else "".
  passages_state    yes / no: one of the five passages itself states the target information (NEED_ALIGNMENT: the
                    information needed to respond to the need). For yes give passage_chunk_id and passage_quote (the
                    exact sentence, verbatim); for no, "" for both.
  original_relation CLAIM_SOURCING: compare the follow-up answer with the original answer's claim: same (the same
                    information), different (a different value, date, entity, order or relation for the same thing),
                    not_comparable (the follow-up answer does not give it). Other families: "n/a".
  original_quote    for same / different: the exact sentence of the original answer with the claim, verbatim; else "".
  original_addresses_need  NEED_ALIGNMENT: yes / no: the ORIGINAL answer responds to the need as written. Else "n/a".
  need_reason       NEED_ALIGNMENT: one sentence why; else "".'''

GEN_JUDGE_SCHEMA = _obj({
    'answers': {'type': 'array', 'items': _obj({
        'index': {'type': 'integer'}, 'gives_target': {'type': 'string', 'enum': ['yes', 'partly', 'no', 'n/a']},
        'addresses_need': {'type': 'string', 'enum': ['yes', 'no', 'n/a']}, 'text_quote': {'type': 'string'}})},
    'passages_state': {'type': 'string', 'enum': ['yes', 'no']}, 'passage_chunk_id': {'type': 'string'},
    'passage_quote': {'type': 'string'},
    'original_relation': {'type': 'string', 'enum': ['same', 'different', 'not_comparable', 'n/a']},
    'original_quote': {'type': 'string'},
    'original_addresses_need': {'type': 'string', 'enum': ['yes', 'no', 'n/a']}, 'need_reason': {'type': 'string'}})


def gen_judge_user(view, cand, answers):
    """answers: [{way: 'without_conversation' | 'in_conversation', question, answer}]."""
    check = dict(family=cand['family'], target=cand.get('target', ''))
    if cand['family'] == 'NEED_ALIGNMENT':
        check['need'] = cand.get('need', '')
    return json.dumps({'earlier_conversation': shown_history(view), 'original_question': view['question'],
                       'original_answer': view['answer'], 'check': check,
                       'passages': [dict(chunk_id=p['chunk_id'], text=p['text']) for p in view['top5']],
                       'answers': [dict(index=i, **a) for i, a in enumerate(answers)]}, ensure_ascii=False)


# --- mtrag_gen_v2 need check (profiles.MTRAG_GEN_V2, 2026-12-11) -------------------------------------------------------
# One call per turn, made before QG stops. It sees the earlier conversation and the current question only: NOT the
# original answer, the passages or any probability, so the need is written from the user's words and not read off the
# answer. The need is fixed for the turn; code checks need_quote against the user's own messages.
NEED_SYSTEM = SHARED + '''

You read one turn of a conversation between a user and a question-answering system. Before anyone looks at the
system's answer, write out what the user needs in THIS turn. You get the earlier conversation (earlier answers
shortened) and the user's current message; you do NOT get the system's answer.
First decide what kind of turn this is: a new information request, a follow-up that depends on the earlier
conversation, or a reaction to an earlier answer (an acknowledgment, a comment, a challenge or correction).
Fields:
  need_status  "clear": one need follows from the user's words; "ambiguous": the user's words (with the earlier
               conversation) allow two or more different needs that would call for different answers.
  need         one sentence: what the user asks for in this turn, or that they acknowledge, comment on or challenge
               an earlier answer (say what they challenge). For "ambiguous": the most likely reading.
  need_quote   the user's own words this need rests on, copied verbatim from the current message or an earlier USER
               message (never from an answer of the system).
  readings     for "ambiguous": the two or three possible needs, one sentence each; else [].
  question     the need asked as ONE self-contained question to the same system, with names and topics written out
               instead of "it" or "that" (at most {max_words} words). Do not name failure types.'''.replace(
    '{max_words}', str(C.MAX_QUESTION_WORDS))

NEED_SCHEMA = _obj({'need_status': {'type': 'string', 'enum': ['clear', 'ambiguous']}, 'need': {'type': 'string'},
                    'need_quote': {'type': 'string'}, 'readings': {'type': 'array', 'items': {'type': 'string'}},
                    'question': {'type': 'string'}})


def need_user(view):
    return json.dumps({'earlier_conversation': shown_history(view), 'current_message': view['question']},
                      ensure_ascii=False)


# v2 judge = the mtrag_gen judge + for NEED_ALIGNMENT a verbatim quote of what the original answer responds with
_ORIG_QUOTE_V1 = '''  original_quote    for same / different: the exact sentence of the original answer with the claim, verbatim; else "".'''
_ORIG_QUOTE_V2 = '''  original_quote    CLAIM_SOURCING, for same / different: the exact sentence of the original answer with the claim,
                    verbatim. NEED_ALIGNMENT: the exact sentence of the ORIGINAL answer that shows what it responds
                    to (its main point), verbatim. Else "".'''
assert _ORIG_QUOTE_V1 in GEN_JUDGE_SYSTEM
GEN_JUDGE_SYSTEM_V2 = GEN_JUDGE_SYSTEM.replace(_ORIG_QUOTE_V1, _ORIG_QUOTE_V2)


# --- mtrag_gen_v3: the need check and the need judge see the earlier conversation in full -----------------------------
_NEED_V2_INPUT = '''You get the earlier conversation (earlier answers
shortened) and the user's current message;'''
_NEED_V3_INPUT = '''You get the earlier conversation in full and the
user's current message;'''
_NEED_V2_STATUS = '''               conversation) allow two or more different needs that would call for different answers.'''
_NEED_V3_STATUS = _NEED_V2_STATUS + '''
               "insufficient_context": the user refers to something (e.g. "the last option", "it") that the earlier
               conversation does not contain, so the need cannot be told. Do not guess a reading.'''
assert _NEED_V2_INPUT in NEED_SYSTEM and _NEED_V2_STATUS in NEED_SYSTEM
NEED_SYSTEM_V3 = NEED_SYSTEM.replace(_NEED_V2_INPUT, _NEED_V3_INPUT).replace(_NEED_V2_STATUS, _NEED_V3_STATUS)
NEED_SCHEMA_V3 = json.loads(json.dumps(NEED_SCHEMA))
NEED_SCHEMA_V3['properties']['need_status']['enum'] = ['clear', 'ambiguous', 'insufficient_context']

_JUDGE_HISTORY_V2 = 'the earlier conversation (earlier answers shortened)'
_JUDGE_HISTORY_V3 = ('the earlier conversation (in full when the family is NEED_ALIGNMENT, else earlier answers '
                     'shortened)')
assert GEN_JUDGE_SYSTEM_V2.count(_JUDGE_HISTORY_V2) == 1
GEN_JUDGE_SYSTEM_V3 = GEN_JUDGE_SYSTEM_V2.replace(_JUDGE_HISTORY_V2, _JUDGE_HISTORY_V3)


def full_history(view):
    """Earlier conversation as the generator got it (no cut)."""
    return [dict(role=m['role'], content=m['content']) for m in view.get('history') or []]


def history_chars(view):
    return sum(len(m['content']) for m in view.get('history') or [])


def need_user_v3(view):
    return json.dumps({'earlier_conversation': full_history(view), 'current_message': view['question']},
                      ensure_ascii=False)


def gen_judge_user_v3(view, cand, answers):
    """v3: the need judge gets the full earlier conversation (the same context the need was written from)."""
    data = json.loads(gen_judge_user(view, cand, answers))
    if cand['family'] == 'NEED_ALIGNMENT':
        data['earlier_conversation'] = full_history(view)
    return json.dumps(data, ensure_ascii=False)


# --- mtrag_gen_v4: need check before the loop, the user's act, readings of an ambiguous need -------------------------
NEED_SYSTEM_V4 = SHARED + '''

You read one turn of a conversation between a user and a question-answering system. Before anyone looks at the
system's answer, write out what the user needs in THIS turn. You get the earlier conversation in full and the user's
current message; you do NOT get the system's answer.
Fields:
  act          what the current message does: "ask" (a new or follow-up information request), "acknowledge"
               (e.g. "OK", "thanks"), "correct" (corrects or adds a constraint), "challenge" (doubts or disputes an
               earlier answer), "comment" (a remark that is not a request).
  need_status  "clear": one need follows from the user's words; "ambiguous": the words (with the earlier
               conversation) allow two or more different needs that would call for different answers;
               "insufficient_context": the user refers to something (e.g. "the last option", "it") that the earlier
               conversation does not contain. Do not guess a reading.
  need         one sentence: what the user needs in this turn (for an acknowledgment or comment: what a fitting
               reply would do, e.g. confirm and close the topic). For "ambiguous": the most likely reading.
  need_quote   the user's own words this need rests on, copied verbatim from the current message or an earlier USER
               message (never from an answer of the system).
  readings     for "ambiguous": the two or three possible needs, each with support_quote = the exact words in the
               conversation (any message, e.g. the list an earlier answer gave) that make this reading possible,
               copied verbatim; else [].
  question     the user's current message rewritten as ONE self-contained message to the same system, with names and
               topics written out instead of "it" or "that" (at most {max_words} words). Keep the SAME act and the
               user's point of view: a question stays a question, an acknowledgment stays an acknowledgment ("OK,
               that answers my question about X."), a challenge stays a challenge. Never ask the system whether the
               user is acknowledging or challenging. Do not name failure types.'''.replace(
    '{max_words}', str(C.MAX_QUESTION_WORDS))
NEED_ACTS = ['ask', 'acknowledge', 'correct', 'challenge', 'comment']
NEED_SCHEMA_V4 = _obj({'act': {'type': 'string', 'enum': NEED_ACTS},
                       'need_status': {'type': 'string', 'enum': ['clear', 'ambiguous', 'insufficient_context']},
                       'need': {'type': 'string'}, 'need_quote': {'type': 'string'},
                       'readings': {'type': 'array', 'items': _obj({'reading': {'type': 'string'},
                                                                   'support_quote': {'type': 'string'}})},
                       'question': {'type': 'string'}})

READINGS_SYSTEM = SHARED + '''

A user's message in a conversation can be read in several ways (given as numbered readings, each with the words in the
conversation that support it). You get the earlier conversation in full, the user's message, the readings, and the
system's ORIGINAL answer. Say which readings the original answer responds to. Do not decide which reading is right.
Fields:
  readings        one entry per reading (same index): responds = yes / partly / no: the original answer responds to
                  this reading (a general explanation of the topic that does not respond to it is "no").
  original_quote  the exact sentence of the ORIGINAL answer that shows what it responds to (its main point), verbatim.
  reason          one sentence.'''
READINGS_SCHEMA = _obj({'readings': {'type': 'array', 'items': _obj({
    'index': {'type': 'integer'}, 'responds': {'type': 'string', 'enum': ['yes', 'partly', 'no']}})},
    'original_quote': {'type': 'string'}, 'reason': {'type': 'string'}})


def readings_user(view, readings):
    return json.dumps({'earlier_conversation': full_history(view), 'user_message': view['question'],
                       'readings': [dict(index=i, reading=r['reading'], support_quote=r['support_quote'])
                                    for i, r in enumerate(readings)],
                       'original_answer': view['answer']}, ensure_ascii=False)


_HYP_USER_NEED = '''
user_need, when given, was written before anyone looked at the answer: the user's act (ask, acknowledge, correct,
challenge, comment) and what they need in this turn (or, when unclear, the possible readings). Write requirements and
probabilities against that need; do not re-interpret the turn. When it lists readings, do not pick one.
'''


_CAND_USER_NEED = '''  (user_need, when given: what the user needs in this turn, written once before any follow-up. Keep every candidate
   consistent with it; do not re-interpret the turn.)
'''


def shown_history(view):
    """Earlier conversation for the QG model: user messages in full, earlier answers cut to HISTORY_ANSWER_CHARS."""
    out = []
    for m in view.get('history') or []:
        text = m['content']
        if m['role'] != 'user' and len(text) > C.HISTORY_ANSWER_CHARS:
            text = text[:C.HISTORY_ANSWER_CHARS] + ' [...]'
        out.append(dict(role=m['role'], content=text))
    return out


_SYSTEM_QUERY_NOTE = '''
system_search_query, when given, is the search query the RAG system wrote by itself from the conversation. The user did
not write it and it may be wrong: it can change, narrow or lose what the user meant. user_need and the user's own words
always win over it. Use it only to notice where the system may have misread the turn (its query asks for something else
than user_need, and the answer follows the query); never take a requirement from it. in_generator_prompt tells whether
the answer generator also received this text.
'''


def _system_query(view, profile):
    return {'system_search_query': view['system_query']} if profile.system_query and view.get('system_query') else {}


def _context(view, profile):
    """Keys shown before the case in multi-turn profiles (none for Dragon Ball: its payload is unchanged)."""
    return {'earlier_conversation': shown_history(view)} if profile.history else {}


def hyp_user(view, profile=DRAGONBALL, user_need=None):
    extra = {'user_need': user_need} if user_need else {}   # mtrag_gen_v4 only
    extra.update(_system_query(view, profile))   # mtrag_gen_v6 only
    return json.dumps({**_context(view, profile), 'original_question': view['question'],
                       'original_answer': view['answer'], profile.list_key: view['top8'], **extra}, ensure_ascii=False)


def with_ids(hypotheses, covered=(), profile=DRAGONBALL):
    """Requirements R1.. and claims C1.. get ids, so a candidate can name its target (structural dedup), and a flag
    evidence_in_top8 (evidence_in_<list_key>; method.covered_refs) so the model does not plan a search that can only
    come back not found."""
    flag = 'evidence_in_' + profile.list_key
    return ([dict(id=f'R{i}', **r, **{flag: f'R{i}' in covered})
             for i, r in enumerate(hypotheses.get('requirements', []), 1)],
            [dict(id=f'C{i}', **{k: v for k, v in c.items() if k != 'quote_verified'}, **{flag: f'C{i}' in covered})
             for i, c in enumerate(hypotheses.get('claims', []), 1)])


def cand_user(view, hypotheses, probs, asked, rejected=None, covered=(), profile=DRAGONBALL, user_need=None):
    """rejected: only on the one retry after every candidate failed the filter (question, family, action,
    target_ref, reason). Without it the prompt is exactly the normal one."""
    requirements, claims = with_ids(hypotheses, covered, profile)
    unsure = [k for k, p in probs.items() if C.UNCERTAIN[0] <= p <= C.UNCERTAIN[1]]
    extra = {'rejected_last_try': rejected} if rejected else {}
    if user_need:   # mtrag_gen_v4 only
        extra['user_need'] = user_need
    extra.update(_system_query(view, profile))   # mtrag_gen_v6 only
    return json.dumps({**_context(view, profile), 'original_question': view['question'],
                       'original_answer': view['answer'],
                       profile.list_key: view['top8'], 'requirements': requirements, 'claims': claims,
                       'current_probabilities': [dict(label=k, p=round(v, 3)) for k, v in probs.items()],
                       'uncertain_labels': unsure,
                       'already_asked': asked, **extra}, ensure_ascii=False)
