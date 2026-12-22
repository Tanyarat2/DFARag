"""Gold-free prompts for pair probes v8 (2026-12-04). Plan prompt unchanged from v7.

Judge (v8): items are new passages from a focused search, or the generator's answer to a follow-up asked over the
original top 5 (all five passages given). A "yes" needs the information and verbatim quotes, as in v6/v7; for an
answer it also names which of the five passages states it.
Check (new in v8): the "opposite" check of a found piece of information. Does the ORIGINAL top 8 already state it
(then a search finding it proves nothing about retrieval), and does the ORIGINAL answer already state it (then the
answer did not omit it)? A "yes" again needs a verbatim quote.
"""
import json

from .prompts_v5 import SHARED, _obj, response_format  # noqa: F401
from .prompts_v7 import PLAN_SCHEMA, PLAN_SYSTEM, plan_user  # noqa: F401  (plan unchanged from v7)

JUDGE_SYSTEM = SHARED + '''

Each item names one requested piece of information from the original question and gives a text:
  kind "passage": a passage returned by a new focused search.
  kind "answer":  the system's answer to a follow-up question, asked over the given five passages.
Decide whether the text itself gives the specific requested information (the specific value, date, name, count,
effect or comparison result asked for, for the same entity and time; not only the same topic or entity):
  yes     it gives it (for "answer": and one of the five passages states the same)
  partly  it gives only some of it, or something the passages do not support
  no      it does not give it (restating the question, general statements, "not specified", or a different fact)
For yes, also give:
  information        the specific requested information, in a few words (e.g. "April 2019", "$20 million")
  text_quote         the exact sentence of the text (the passage, or the answer) that states it, copied verbatim
  passage_chunk_id   for kind "answer": the chunk_id of the passage that states it; for kind "passage": ""
  passage_quote      for kind "answer": the exact sentence of that passage that states it, copied verbatim; else ""
For partly or no, give "" for all four.'''

JUDGE_SCHEMA = _obj({'verdicts': {'type': 'array', 'items': _obj({
    'index': {'type': 'integer'}, 'verdict': {'type': 'string', 'enum': ['yes', 'partly', 'no']},
    'information': {'type': 'string'}, 'text_quote': {'type': 'string'}, 'passage_chunk_id': {'type': 'string'},
    'passage_quote': {'type': 'string'}})}})

CHECK_SYSTEM = SHARED + '''

Each item gives one specific piece of information (with what it answers) and a text to search:
  kind "original_passages": the passages the system originally retrieved (with chunk_id).
  kind "original_answer":   the system's original answer.
Decide whether the text already states this same specific information (same value, date, name or outcome, for the
same entity and time; wording may differ). Stating only the topic, the entity, or a different value is not stating it.
  yes  it states it; give quote = the exact sentence that states it, copied verbatim, and chunk_id = the passage's
       chunk_id (for kind "original_answer": "")
  no   it does not state it; give "" for quote and chunk_id'''

CHECK_SCHEMA = _obj({'verdicts': {'type': 'array', 'items': _obj({
    'index': {'type': 'integer'}, 'verdict': {'type': 'string', 'enum': ['yes', 'no']},
    'quote': {'type': 'string'}, 'chunk_id': {'type': 'string'}})}})


def judge_user(view, items):
    return json.dumps({'original_question': view['question'],
                       'items': [dict(index=i, **item) for i, item in enumerate(items)]}, ensure_ascii=False)


def check_user(view, items):
    return json.dumps({'original_question': view['question'],
                       'items': [dict(index=i, **item) for i, item in enumerate(items)]}, ensure_ascii=False)
