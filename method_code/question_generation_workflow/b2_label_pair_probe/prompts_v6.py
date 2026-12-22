"""Gold-free prompts for pair probes v6 (2026-12-04). Same inputs as v5 (the trace a static method also gets).

Change from v5: the judge must quote its evidence. For a "yes" it gives the requested information and the exact
sentence(s) that state it; the code accepts the "yes" only if every quote appears verbatim in the text it cites.
"""
import json

from .prompts_v5 import PLAN_SCHEMA, PLAN_SYSTEM, SHARED, _obj, plan_user, response_format  # noqa: F401  (unchanged)

JUDGE_SYSTEM = SHARED + '''

Each item names one requested part of the original question and gives a text:
  kind "passage": a passage found by a new search.
  kind "answer":  the system's answer to a follow-up question, plus the passage it should be consistent with.
Decide whether the text itself gives the specific requested information (the specific fact, value, date, entity or
outcome asked for, not only the same topic or entity):
  yes     it gives the specific requested information (for "answer": and the passage states the same)
  partly  it gives only some of it, or something the passage does not support
  no      it does not give it (restating the question, general statements, "not specified", or a different fact)
For yes, also give:
  information     the specific requested information, in a few words (e.g. "March 2019", "$20 million")
  text_quote      the exact sentence from the text (the passage, or the answer) that states it, copied verbatim
  passage_quote   for kind "answer": the exact sentence from the given passage that states it, copied verbatim;
                  for kind "passage": ""
For partly or no, give "" for all three.'''

JUDGE_SCHEMA = _obj({'verdicts': {'type': 'array', 'items': _obj({
    'index': {'type': 'integer'}, 'verdict': {'type': 'string', 'enum': ['yes', 'partly', 'no']},
    'information': {'type': 'string'}, 'text_quote': {'type': 'string'}, 'passage_quote': {'type': 'string'}})}})


def judge_user(view, items):
    return json.dumps({'original_question': view['question'],
                       'items': [dict(index=i, **item) for i, item in enumerate(items)]}, ensure_ascii=False)
