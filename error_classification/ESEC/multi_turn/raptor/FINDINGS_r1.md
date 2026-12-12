# Raptor multi-turn pilot r1: problems found (2026-12-07)

Run: `runs/raptor20_b0_luna_r1` (B0, luna, 20 turns, $0.876). No human labels yet, so nothing below is an accuracy figure. Each problem was checked against the saved predictions.

| # | Problem | Evidence in r1 | Root cause | Affects other RAGs? |
|---|---|---|---|---|
| 0 | No E9 on 8 UNANSWERABLE turns | `e9_assessment.status = unknown` on all 8 | `--answerability-tasks` was not passed (my mistake). Fixed in `run_pilot_r2.sh`; offline check: 20/20 verified | Yes. Always pass `dataset/mtrag_reference/generation_tasks/reference.jsonl` |
| 1 | The multi-turn run is **not** ours_v2 | `run_multiturn.py` builds `StagedFailureClassifier` with default options. None of ours_v2's options are set (unanswerable_shortcut, compact prompts, chunking anchor, E7 document rule) | The multi-turn entry point has no option flags | Yes. We must decide which ours_v2 options apply to multi-turn |
| 2 | E13 on 12/20 turns, mostly "supplied fact transformed / generalised" | All 12 E13 reasons have this wording, none is about history | The E13 definition includes "transforms", so any paraphrase drift becomes E13. This is the same E13 overuse seen in single-turn practice40 | Yes |
| 3 | Bad Raptor query rewrites are not diagnosed | C44: the rewrite asks the turn-1 question. C17: the rewrite drops the user's correction. C33: "should" became "can". Labels given: E5/E10/E13 with passage-based reasons | The classifier uses the rewrite only as an interpretation *hint* for the resolver (`evidence/question_hint.py`). It never treats the rewrite as the actual retrieval input that can be wrong | Yes. Each RAG must record the real retrieval query (or none) |
| 4 | The resolver carries in too much history | C58: "credit rating/credit score" was resolved as "... and how they relate to the cosigner". E5 was then given because retrieval "does not explain the cosigner". C84 is similar (car loan) | The resolver prompt has no rule separating what is needed to complete the question from background topics | Yes |
| 5 | E10 is accepted while its own reason hedges | 7 E10 turns. Claims are `relation=unsupported, application=unknown` with reasons such as "absence alone does not establish invention". Reason sentences are repeated | Claim-to-label aggregation counts any unsupported claim, including generic advice | Yes |
| 6 | C76 ("EDGAR") has no label | The answer names a filing system, not accounting standards | It should get E9 with the answerability fix. Check in r2 whether the content error is also caught | |

## Fix direction (not implemented; needs the user's choice)

Code covered by the ours_v2 hashes must not be edited. Fixes go into a new multi-turn version (new files or new default-off options), checked on Raptor r1/r2 offline where possible, then scored once human labels exist.

1. Multi-turn config: choose and record the options (at least `unanswerable_shortcut` behaviour for verified UNANSWERABLE).
2. E13: require a cited supplied fact plus a concrete wrong binding (entity, relation, event, direction). Generalisation or over-specification is not E13.
3. Rewrite check: if a recorded retrieval query exists and it differs in meaning from the resolved need, record it as retrieval-input evidence for E6 (mapping in CLAUDE.md 5c). Gold-free, so B2-H can also ask about it.
4. Resolver: split `core_need` (only what the current turn needs to be complete) from `background`. Retrieval and generation checks use `core_need`.
5. E10: count only specific factual content (named entity, number, rule) that is absent from passages and history. Generic advice does not count. Remove repeated reason sentences.

Data each RAG export must contain: the actual retrieval query (or an explicit "raw question"), the generator's history exposure, the answerability source, and `retrieved_k` / `generator_k`.
