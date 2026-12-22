"""Dataset profiles for B2-H (2026-12-09). The method (method.py) and the prompts (prompts.py) are the same for every
dataset; a profile says only what differs between datasets:

  retrieve_k      how many passages the original run retrieved (Dragon Ball 8, mtRAG 20; CLAUDE.md section 3)
  list_key        the JSON key of that list in the prompts ("top8" / "top20")
  labels          labels a follow-up can inform. mtRAG drops E1-E3 (reference passages only, not assessable;
                  dataset/evaluation_split/EVALUATION_RULES.md)
  families        question families. mtRAG drops CHUNK_INTEGRITY (E1-E3) and adds HISTORY_RESOLUTION on turns
                  that have an earlier conversation
  doc_of          chunk id -> document id (anchor check pools the chunks of one document)
  inputs          the only case fields the view may read (gold-free whitelist, recorded in decision.json)

The Dragon Ball profile reproduces the earlier prompts byte for byte (tests/test_profiles.py checks the hashes).
A view is the gold-free case the method sees:
  question, answer, top8 (= the ORIGINAL retrieved list, K = retrieve_k, each with chunk_id, text, generator_saw),
  top5 (the passages the generator saw), history (earlier conversation the generator saw; [] for single-turn).
The internal key stays "top8" for every dataset (shared code); prompts show it under list_key.
"""
from dataclasses import replace, dataclass, field
from typing import Callable

from b2_label_pair_probe.method_v5 import ALLOWED_CASE_FIELDS, trace_view
from b2_label_pair_probe.method_v8 import doc_of as dragonball_doc_of

from . import config as C

ALL_LABELS = ('E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E10', 'E12', 'E13', 'E14', 'E15', 'E16')
BASE_FAMILIES = ('CHUNK_INTEGRITY', 'REQUIREMENT_COVERAGE', 'CLAIM_SOURCING', 'NEED_ALIGNMENT', 'TEMPORAL_CHECK',
                 'NUMERIC_CHECK')
HISTORY_FAMILY = 'HISTORY_RESOLUTION'


@dataclass(frozen=True)
class Profile:
    name: str
    retrieve_k: int
    list_key: str
    labels: tuple
    families: tuple
    doc_of: Callable = field(compare=False)
    inputs: tuple = ()
    history: bool = False                 # the dataset is multi-turn (views may carry an earlier conversation)
    max_new_passages: int = C.MAX_NEW_PASSAGES
    actions: tuple = ('search', 'generator_top5')
    history_actions: tuple = ()           # actions allowed only on turns with an earlier conversation
    generation_only: bool = False         # generation-stage profile: no search, generation labels only (prompts.py)
    need_check: bool = False              # mtrag_gen_v2: one dedicated need check per turn before stopping (method.py)
    need_full_history: bool = False       # mtrag_gen_v3: need check + need judge see the earlier conversation in full
    need_first: bool = False              # mtrag_gen_v4: need check BEFORE the loop; ambiguous needs -> readings check
    feasible_eig: bool = False            # mtrag_gen_v4: if_found kept inside the range that gives a valid if_not_found
    unknown_outcome: bool = False         # mtrag_gen_v4: an answer the judge could not verify -> 'unknown', no update
    diagnostic_v5: bool = False           # exact multi-span evidence, bound claims and cross-target dedup
    system_query: bool = False            # mtrag_gen_v6: hypotheses + candidates see the RAG's own rewritten search query

    clean_questions: bool = False         # mtrag_gen_v7: no internal ids in questions; need question follows the intent
    plain_questions: bool = False         # mtrag_gen_v8: no question may point at "the passages"; need adds no topic
    ask_unclear: bool = False             # mtrag_gen_v10: the main question is also asked when the need is ambiguous
    suspects_first: bool = False          # mtrag_gen_v9: claims with doubtful passage support are asked about first
    keep_context: bool = False            # mtrag_gen_v11: need question keeps the user's names + conversation context
    fill_if_found: bool = False           # mtrag_gen_v10_iffound: candidates with no if_found at all -> one repair call
    repair_quotes: bool = False           # mtrag_gen_v10_fix: follow-up answer without a verified quote -> one judge repair

    def families_for(self, view):
        """HISTORY_RESOLUTION only when this turn has an earlier conversation (not in the generation-only profile:
        its NEED_ALIGNMENT pair covers the conversation)."""
        extra = self.history and view.get('history') and not self.generation_only
        return self.families + ((HISTORY_FAMILY,) if extra else ())

    def actions_for(self, view):
        return self.actions + (self.history_actions if self.history and view.get('history') else ())


DRAGONBALL = Profile('dragonball', C.RETRIEVE_K, 'top8', ALL_LABELS, BASE_FAMILIES, dragonball_doc_of,
                     inputs=tuple(ALLOWED_CASE_FIELDS))


def mtrag_doc_of(chunk_id):
    """mtRAG passage ids are '<document>-<start>-<end>' (e.g. 280081-0-1578)."""
    return str(chunk_id).split('-')[0]


MTRAG_INPUTS = ('case_id', 'question', 'answer', 'retrieved_documents[].id/text',
                'generation_trace.turn.generation_passages', 'generation_history')
MTRAG = Profile('mtrag', C.MTRAG_RETRIEVE_K, 'top20', tuple(l for l in ALL_LABELS if l not in ('E1', 'E2', 'E3')),
                tuple(f for f in BASE_FAMILIES if f != 'CHUNK_INTEGRITY'), mtrag_doc_of, inputs=MTRAG_INPUTS,
                history=True)

# Generation-stage profile (2026-12-10, user: "help the generation part more"). Why (MESEC B0 on 201 mtRAG turns,
# result/multi_turn/b0/missed_labels_20261210.json; Raptor B2 run raptor25_b2h_r1): E4 is a code rule in MESEC (a
# probe cannot change it) and search probes only fed E5/E6/E10 over-calls (off-topic new passages); MESEC misses E14
# most (34 of 38 human E14) on all three RAGs. So: generation labels only, no search, every probe goes to the
# generator over the SAME 5 original passages, with or without the original conversation (generator_history), so a
# probe tests the generation stage alone. Same method otherwise (hypotheses, EIG selection, filter, quote-checked judge).
GEN_LABELS = ('E10', 'E12', 'E13', 'E14', 'E15', 'E16')
# Three probe types (user, 2026-12-10): coverage (E12, can also refute it), claim (E10/E13; numbers, dates and order of
# events are asked here, so E15/E16 stay as labels without their own family: 1 and 0 human labels in 201 turns), need
# (E14; on turns with a conversation always a pair: without and with the original conversation).
GEN_FAMILIES = ('REQUIREMENT_COVERAGE', 'CLAIM_SOURCING', 'NEED_ALIGNMENT')
MTRAG_GEN = Profile('mtrag_gen', C.MTRAG_RETRIEVE_K, 'top20', GEN_LABELS, GEN_FAMILIES, mtrag_doc_of,
                    inputs=MTRAG_INPUTS, history=True, actions=('generator_top5',),
                    history_actions=('generator_pair',), generation_only=True)

# mtrag_gen_v2 (2026-12-11, after Raptor_N run raptor_n_gen_r2 + a pasted Codex review, user agreed "A, free code only"):
# in r2 the need was asked only when E14 looked uncertain (prior 0.01-0.03 or 0.99 -> never asked), the need text
# changed between probes (C52) and the pair used two different wordings. v2: NEED_ALIGNMENT is no longer a candidate
# family; every turn gets ONE dedicated need check before QG stops, whatever the probabilities (the check does not force
# any label). The need is written once from the user's words (quote-checked, answer-blind) and never changes; an
# ambiguous or unverified need is recorded and not asked. Its quota (2 with a conversation: the SAME question without
# and inside the conversation; else 1) is reserved from the start; the 6-question ceiling is unchanged.
MTRAG_GEN_V2 = Profile('mtrag_gen_v2', C.MTRAG_RETRIEVE_K, 'top20', GEN_LABELS, ('REQUIREMENT_COVERAGE', 'CLAIM_SOURCING'),
                       mtrag_doc_of, inputs=MTRAG_INPUTS, history=True, actions=('generator_top5',),
                       generation_only=True, need_check=True)

# mtrag_gen_v3 (2026-12-11, user "ok do v3 ก", after Raptor_N run raptor_n_gen_v2_r2): v2 + the need check and the
# need judge see the earlier conversation IN FULL (v2 cut earlier answers to 1,200 chars, so e.g. "the last option" could
# not be resolved: dc1a#2), up to config.NEED_HISTORY_MAX_CHARS; a new status insufficient_context (what the user refers
# to is not in the conversation, or the conversation is over the cap) is kept apart from a real ambiguity. Both are
# recorded and not asked (option ก). Candidates, hypotheses and the other judges are unchanged (still cut).
MTRAG_GEN_V3 = replace(MTRAG_GEN_V2, name='mtrag_gen_v3', need_full_history=True)

# mtrag_gen_v4 (2026-12-11, after a pasted review of Raptor_N v2 r2, all points checked on the saved run):
# (1) feasible EIG: in r2, 23 of 37 regular rounds had an if_found that made if_not_found negative or > 1 (clipped);
#     v4 keeps each if_found inside the range that gives a valid if_not_found, so expected posterior = prior exactly;
# (2) unknown: 9 rounds whose answer could not be verified were counted as not_found; v4 records 'unknown', no update;
# (3) need first: the need check runs BEFORE the loop (one fixed reading for every candidate) and records the user's
#     act (ask / acknowledge / correct / challenge / comment); the probe keeps that act (r2 turned "OK" into a question
#     asking the system whether IT was acknowledging);
# (4) ambiguous / insufficient-context needs are not skipped: the possible readings (each with a quote from the
#     conversation) and which of them the original answer responds to (quote-checked) go to the classifier as a
#     review finding. No follow-up is asked for them (that part is static evidence, reported separately).
MTRAG_GEN_V4 = replace(MTRAG_GEN_V3, name='mtrag_gen_v4', need_first=True, feasible_eig=True, unknown_outcome=True)
MTRAG_GEN_V5 = replace(MTRAG_GEN_V4, name='mtrag_gen_v5', diagnostic_v5=True)
# v6 (2026-12-12, user): v5 + the RAG's own rewritten search query (written by the RAG's Qwen3-8B, not gold), because
# the mtRAG B1 (Xie) subquestions were made from it. Shown as a system output that may be wrong, only to the hypotheses
# and candidates calls; the need check stays blind to it, so a wrong rewrite cannot become the user's need.
MTRAG_GEN_V6 = replace(MTRAG_GEN_V5, name='mtrag_gen_v6', system_query=True,
                       inputs=MTRAG_INPUTS + ('rewritten_query', 'generation_trace.turn.answer_prompt/generation_messages'
                                              ' (only: does it contain the rewritten query)'))

# v7 (2026-12-12, after reading the v6 questions): v6 + question text only (diagnostic_v7.py): 7 of 117 v6 rounds sent
# an internal id to the RAG ('For claim C3, ...') and some need questions were statements although the user wanted
# information. The v7 evidence filter is separate (lean_mtrag.py --evidence v7) and also runs on saved v6 runs.
MTRAG_GEN_V7 = replace(MTRAG_GEN_V6, name='mtrag_gen_v7', clean_questions=True)

# v8 (2026-12-12, v7 failed its preset check): v7 + question text only (diagnostic_v8.py): questions pointing at "the
# passages" are rejected by code, and the need question adds no topic the user did not ask about.
MTRAG_GEN_V8 = replace(MTRAG_GEN_V7, name='mtrag_gen_v8', plain_questions=True)

# v9 (2026-12-12, user): v8 + which claims are asked about (diagnostic_v9.py): claims without passage support, or with a
# condition no passage states, are asked first, even when no label is uncertain. Designed on Raptor (development set).
MTRAG_GEN_V9 = replace(MTRAG_GEN_V8, name='mtrag_gen_v9', suspects_first=True)

# v10 (2026-12-13, user): v8 (NOT v9, which failed its check) + the main question is asked on ambiguous turns too
# (diagnostic_v10.py). Same prompts as v8.
MTRAG_GEN_V10 = replace(MTRAG_GEN_V8, name='mtrag_gen_v10', ask_unclear=True)

# v11 (2026-12-16, user): v10 + a code check of the need question (the user's names kept; a short or referring message
# carries the context the earlier conversation fixes); only when it finds a problem, one answer-blind call revises it
# (diagnostic_v11.py). Turns the check passes run exactly as v10. Designed on the 110 used turns (development).
MTRAG_GEN_V11 = replace(MTRAG_GEN_V10, name='mtrag_gen_v11', keep_context=True)

# v10_iffound (2026-12-20, user "try if found"): v10 + when EVERY candidate of a candidates reply has an empty if_found
# (no predicted label change, so EIG = 0 and B2 stops), one repair call asks for if_found again (method.py, propose).
# Replies that already give if_found run exactly as v10. Found on Qwen3-32B (48% of turns); disclose: post-hoc.
MTRAG_GEN_V10_IFFOUND = replace(MTRAG_GEN_V10, name='mtrag_gen_v10_iffound', fill_if_found=True)

# v10_fix (2026-12-20, user "fix code"): v10_iffound + one judge repair call when a follow-up answer has no verified
# quote (gen_probe.repair_quotes). Qwen3-32B quoted the passages / original answer instead of the follow-up answer in
# 514 of 764 quotes of its unknown rounds. Kept only if more answers verify; the code check is unchanged. Post-hoc.
MTRAG_GEN_V10_FIX = replace(MTRAG_GEN_V10_IFFOUND, name='mtrag_gen_v10_fix', repair_quotes=True)

PROFILES = {'dragonball': DRAGONBALL, 'mtrag': MTRAG, 'mtrag_gen': MTRAG_GEN, 'mtrag_gen_v2': MTRAG_GEN_V2,
            'mtrag_gen_v3': MTRAG_GEN_V3, 'mtrag_gen_v4': MTRAG_GEN_V4, 'mtrag_gen_v5': MTRAG_GEN_V5,
            'mtrag_gen_v6': MTRAG_GEN_V6, 'mtrag_gen_v7': MTRAG_GEN_V7, 'mtrag_gen_v8': MTRAG_GEN_V8,
            'mtrag_gen_v9': MTRAG_GEN_V9, 'mtrag_gen_v10': MTRAG_GEN_V10,
            'mtrag_gen_v11': MTRAG_GEN_V11, 'mtrag_gen_v10_iffound': MTRAG_GEN_V10_IFFOUND,
            'mtrag_gen_v10_fix': MTRAG_GEN_V10_FIX}


def dragonball_view(case):
    view = trace_view(case)
    view['history'] = []
    return view


def same_text(a, b):
    return ' '.join(str(a or '').split()).lower() == ' '.join(str(b or '').split()).lower()


def system_query(row):
    """mtrag_gen_v6: the search query the RAG wrote itself, or None when it equals the user's message (first turns).
    in_generator_prompt: whether the generator also got this text (Vector puts it in its prompt)."""
    query = row.get('rewritten_query') or ''
    if not query.strip() or same_text(query, row['question']):
        return None
    turn = row['generation_trace']['turn']
    messages = turn.get('generation_messages') or []
    sent = [turn.get('answer_prompt') or ''] + [str(m.get('content') or '') for m in messages if isinstance(m, dict)]
    flat = ' '.join(query.split())
    return dict(text=query, in_generator_prompt=any(flat in ' '.join(str(s).split()) for s in sent))


def mtrag_view(row, profile=None):
    """Gold-free view of one mtRAG turn (Failure_data/<RAG>.jsonl row). Reads ONLY the fields in MTRAG_INPUTS:
    never gold, gold_answers, gold_documents, gold_support, answerability, judge_evaluation, labels, the reference
    conversation (`conversation`, `history`), or the query rewrite (hidden from MESEC too, team decision 2026-12-08),
    except with a system_query profile (mtrag_gen_v6), which adds view['system_query']."""
    given = row['generation_trace']['turn']['generation_passages']   # exact passages (text) the generator got
    ids5 = [p['id'] for p in given]
    top = [dict(chunk_id=d['id'], text=d['text'], generator_saw=d['id'] in ids5)
           for d in row['retrieved_documents'][:C.MTRAG_RETRIEVE_K]]
    history = [dict(role=m['role'], content=m['content']) for m in row.get('generation_history') or []]
    view = dict(case_id=row['case_id'], question=row['question'], answer=row['answer'], top8=top,
                top5=[dict(chunk_id=p['id'], text=p['text']) for p in given], history=history)
    if profile is not None and profile.system_query:
        view['system_query'] = system_query(row)
    return view
