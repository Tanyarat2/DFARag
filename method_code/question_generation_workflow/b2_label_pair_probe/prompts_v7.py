"""Gold-free prompts for pair probes v7 (2026-12-04). Same inputs as v5/v6; the judge (with quotes) is v6's.

Change from v6: the plan step asks for the SPECIFIC information each part requests (value, date, name, count,
effect, comparison result), counts a part as addressed only when the answer gives that specific information, and
accepts a passage as support only when it states that specific information.
"""
from .prompts_v5 import SHARED, plan_user, response_format  # noqa: F401
from .prompts_v6 import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_user  # noqa: F401
from .prompts_v5 import PLAN_SCHEMA  # noqa: F401  (same fields)

PLAN_SYSTEM = SHARED + '''

You get the original question, the system's original answer, and the passages the system retrieved for it (its top
8, each with chunk_id and generator_saw = whether the answer generator received it).

Split the original question into the specific pieces of information it asks for (usually 1 to 5). Each part must
name the exact kind of information requested and whose it is: a value or amount, a date or time, a name, a count, a
specific effect or measure, or a comparison result. For example write "value of Artistic Creations Inc.'s April 2019
asset acquisition", not "Artistic Creations Inc.'s acquisition". A comparison question has one part for each compared
item (the information being compared) and one part for the comparison result. Do not add parts the question does not
ask for. For each part give:
  part              the specific requested information, as a short phrase
  answer_status     addressed: the original answer gives that specific information itself (the value, the date,
                               the name ...); mentioning the entity, event or topic without it is not addressed
                    not_addressed: the original answer does not give that specific information
                    declined: the original answer says that information is not available
  support_chunk_id  the chunk_id of a retrieved passage that itself states that specific information (the value,
                    the date ... not only the entity or event); prefer one the generator saw; "" if no passage does
  conflict          true only if answer_status is addressed and the answer's information for this part contradicts
                    the passage named in support_chunk_id; otherwise false
  question          one short self-contained question (at most 25 words) asking for exactly this information, using
                    the entity names, dates and terms of the original question; do not state an answer'''
