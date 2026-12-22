"""Pair probes, version 1: decide between ours_v2's main label and the label it is most often confused with.

Per case (plan: question_generation_workflow/pair_probe_plan.md):
  1. ours_v2's main label (unchanged; taken from its saved run).
  2. The pair map gives which test, if any, applies to that main label; signals.py says whether the case qualifies.
  3. One model call writes the follow-up questions; the local Dragon Ball RAG answers them.
  4. A rule (E4 test) or one judge call (E12 test) gives the observation. Switch only when it clearly supports the
     other label; otherwise keep ours_v2's label.

Services are injected so tests and dry runs need no network or GPU:
  llm(stage, system, user, schema) -> dict
  rag.retrieve(question, k) -> [chunk_id, ...]                 fresh initial retrieval (top k)
  rag.answer_with_context(question, passages) -> str            generator only, on the given passages
"""
from . import prompts
from .signals import assert_label_free, case_signals

VERSION = 'pair_probe_v3'   # v3: E4 pre-check against all top 8 and 'needed'; E12 only asked-for points, stricter judge
# v2: the E12 test compared the answer with the reference answer's key points (v1: question parts)
RETRIEVE_K = 8          # the RAG's own initial retrieval depth
MAX_PROBES = 2          # at most two follow-up questions per case

# Main label -> tests to try, in order. Chosen from the 50 development/practice cases (section 3 of the plan).
PAIR_MAP = {'E5': ('E4',), 'E6': ('E4',), 'E13': ('E4', 'E12'), 'E15': ('E4', 'E12'), None: ('E4', 'E12')}
NOT_PROBED = {
    'E4': 'main label right 13/15 on tuning cases; E4->E12 confusion seen only in held-out',
    'E7': 'right 6/6 on tuning cases, and the E4 test would fire on most of them (E7->E4 seen only in held-out)',
    'E1': 'E1 vs E3 has no reliable signal on tuning cases (boundary-split check does not fire on the E3 cases)',
    'E9': 'main label right 5/6 on tuning cases',
}


def plan_case(main, signals):
    """Which test runs, or why none does."""
    tests = PAIR_MAP.get(main)
    if tests is None:
        return None, NOT_PROBED.get(main, f'no pair defined for main label {main}')
    if 'E4' in tests and signals['missed_by_retrieval']:
        return 'E4', 'reference excerpts missing from the original retrieval'
    if 'E12' in tests and signals['all_in_context']:
        return 'E12', 'all reference excerpts were in the generator context'
    return None, 'case does not qualify for the tests of this main label'


def run_e4_test(case, signals, llm, rag):
    facts = signals['missed_by_retrieval'][:4]
    reply = llm('e4_questions', prompts.E4_SYSTEM, prompts.e4_user_v3(case, facts), prompts.E4_SCHEMA)
    original = {c.get('chunk_id') for c in case.get('retrieved_candidates') or []}
    # Only a fact that is needed and absent from all of the original top 8 is searched for (E4 definition).
    eligible = [f for f in reply.get('facts', []) if isinstance(f.get('fact_index'), int) and 0 <= f['fact_index'] < len(facts)
                and f.get('needed') is True and f.get('in_passages') is False and f.get('question', '').strip()]
    probes = []
    for item in eligible[:MAX_PROBES]:
        index = item['fact_index']
        fact = facts[index]
        retrieved = rag.retrieve(item['question'], RETRIEVE_K)
        found = [c for c in retrieved if c in fact['chunk_ids']]
        probes.append(dict(fact_index=index, fact_excerpt_id=fact['id'], question=item['question'], retrieved=retrieved,
                           fact_chunks=fact['chunk_ids'], found_chunks=found,
                           new_chunks=[c for c in found if c not in original]))
    # Only a chunk of the fact that the original top 8 did not return counts (an excerpt can span two chunks).
    hit = any(p['new_chunks'] for p in probes)
    observation = ('a focused search finds missing evidence the question needs' if hit else
                   'a focused search does not find the missing evidence' if probes else
                   'no needed fact is absent from the original top 8' if reply.get('facts') else 'no usable reply')
    return dict(test='E4', questions_reply=reply, probes=probes, observation=observation, supports_alternative=hit)


def run_e12_test(case, llm, rag):
    reply = llm('e12_questions', prompts.E12_SYSTEM, prompts.e12_user(case), prompts.E12_SCHEMA)
    parts = reply.get('parts', [])
    missing = [p for p in parts if p.get('status') == 'missing' and p.get('question', '').strip()][:MAX_PROBES]
    context = [dict(chunk_id=c['chunk_id'], text=c['text']) for c in case.get('generation_context') or []]
    followups = [dict(part=p['part'], question=p['question'], answer=rag.answer_with_context(p['question'], context))
                 for p in missing]
    verdicts = []
    if followups:
        judged = llm('e12_judge', prompts.JUDGE_SYSTEM, prompts.judge_user_v3(case, followups), prompts.JUDGE_SCHEMA)
        verdicts = [v for v in judged.get('verdicts', []) if isinstance(v.get('index'), int) and 0 <= v['index'] < len(followups)]
        for v in verdicts:
            followups[v['index']]['verdict'] = v['verdict']
    hit = any(f.get('verdict') == 'yes' for f in followups)
    if not missing:
        observation = 'the original answer misses no essential part' if parts else 'no parts returned'
    else:
        observation = ('with the same passages, a missing part is answered correctly' if hit else
                       'with the same passages, the missing parts are still not answered correctly')
    return dict(test='E12', parts_reply=reply, followups=followups, observation=observation, supports_alternative=hit)


def plan_add(labels, signals):
    """Add mode: probe any case whose signal qualifies, unless ours_v2 already lists that label."""
    if signals['missed_by_retrieval']:
        return (None, 'E4 already listed by ours_v2') if 'E4' in labels else ('E4', 'reference excerpts missing from the original retrieval')
    if signals['all_in_context']:
        return (None, 'E12 already listed by ours_v2') if 'E12' in labels else ('E12', 'all reference excerpts were in the generator context')
    return None, 'no test signal (no reference excerpt located, or only some in the context)'


def run_case_add(case, main, labels, llm, rag):
    """Add mode (2026-12-04): the main label never changes; a supported test label is added to the found labels."""
    assert_label_free(case)
    signals = case_signals(case)
    labels = list(labels or [])
    test, why = plan_add(labels, signals)
    record = dict(version=VERSION + '_add', ours_v2_main=main, ours_v2_labels=labels,
                  signals={k: v for k, v in signals.items() if k != 'missed_by_retrieval'},
                  missed_excerpt_ids=[f['id'] for f in signals['missed_by_retrieval']], test=test, test_reason=why)
    if test is None:
        return dict(record, final=main, labels=labels, added=[], decision='not probed: ' + why)
    result = run_e4_test(case, signals, llm, rag) if test == 'E4' else run_e12_test(case, llm, rag)
    added = [test] if result['supports_alternative'] else []
    return dict(record, probe=result, final=main, labels=labels + added, added=added,
                decision=(f'add {test}: ' if added else f'nothing added: ') + result['observation'])


def run_case(case, main, llm, rag):
    """Returns the decision record. `main` is ours_v2's main label (None when it gave none)."""
    assert_label_free(case)
    signals = case_signals(case)
    test, why = plan_case(main, signals)
    record = dict(version=VERSION, ours_v2_main=main, signals={k: v for k, v in signals.items() if k != 'missed_by_retrieval'},
                  missed_excerpt_ids=[f['id'] for f in signals['missed_by_retrieval']], test=test, test_reason=why)
    if test is None:
        return dict(record, final=main, switched=False, decision='not probed: ' + why)
    result = run_e4_test(case, signals, llm, rag) if test == 'E4' else run_e12_test(case, llm, rag)
    final = test if result['supports_alternative'] else main
    return dict(record, probe=result, final=final, switched=final != main,
                decision=(f'switch to {test}: ' if final != main else f'keep {main}: ') + result['observation'])
