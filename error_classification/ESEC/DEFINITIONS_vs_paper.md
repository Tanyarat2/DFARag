# ESEC labels vs the RAGEC paper (2026-12-09)

Paper: Leung et al., "Classifying and Addressing the Diversity of Errors in Retrieval-Augmented Generation
Systems", arXiv 2510.13975v2 (15 Jan 2026; https://arxiv.org/abs/2510.13975v2). Definitions checked against the
paper text (HTML v2, sections 1-5 + Limitations; appendices not read verbatim) and its released code
`rag/dragonball_rag/autoeval/errorclassification/error_categories.py`; the two agree.
Ours: `error_classification/evidence_staged_method/taxonomy/labels.py` (SESEC), multi-turn overrides in
`error_classification/ESEC/multi_turn/prompts.py` and the add-ons `e8_rule.py`, `e9_partial.py`,
`e13_abstention.py`, `e12_coverage.py` (MESEC).

Verdict key: **same** = same meaning, ours only adds evidence rules; **operationalized** = same meaning, but we
decide it with a concrete rule/threshold the paper does not give; **extended** = ours covers cases the paper's
wording does not.

| Label | Paper (short) | SESEC (Dragon Ball) | MESEC (mtRAG) | Verdict |
|---|---|---|---|---|
| E1 Overchunking | chunks too small, context lost | same; code anchor rule for E1 | not assessed (no chunk data) | same |
| E2 Underchunking | chunks too large, mixed topics | same | not assessed | same |
| E3 Context Mismatch | arbitrary boundaries split linked info | same | not assessed | same |
| E4 Missed Retrieval | retrieved chunks lack the info needed from the ground-truth docs | essential fact needed but not in retrieved top 8 (fact-level) | **fewer than 50% of gold docs retrieved** (annotators' rule) | SESEC same; MESEC operationalized (document-level proxy) |
| E5 Low Relevance | retrieved chunks only loosely related | same + must cite the weak passages | same, multi-turn wording | same |
| E6 Semantic Drift | keyword match but wrong intent | same + must name the mismatch | same, multi-turn wording | same |
| E7 Low Recall | needed chunks retrieved but ranked too low, not forwarded | **at least 50% of retrieved gold docs dropped by rerank** | same rule | operationalized |
| E8 Low Precision | irrelevant chunks ranked high and forwarded over the relevant ones | gold docs not in the reranked top 3 (professor's rule) | gold kept after rerank: 1 kept must be rank 1; 2+ kept need >50% in top 3 | operationalized (rank proxy: does not check that the higher chunks *mislead*) |
| E9 Abstention Failure | should have abstained but gave an incorrect answer | "should have abstained" = dataset marks the question UNANSWERABLE, and the answer still answers it | same + PARTIAL turns: answers the part the reference says is unavailable | same (PARTIAL = the paper's meaning applied to the unavailable part) |
| E10 Fabricated Content | info not in the source chunks, unverifiable | same, checked claim by claim against generator input | same | same |
| E11 Parametric Overreliance | relies on internal knowledge, not the chunks | same, but only with observable evidence (so almost never assigned) | same | same (stricter) |
| E12 Incomplete Answer | **response is correct but missing critical details** | same + the missing detail must be in the generator's context (otherwise it is an upstream failure) | **+ unnecessary abstention** (says "no information" although the top 5 has it); E13 on a pure abstention -> E12; reference-coverage check | SESEC same; MESEC **extended** |
| E13 Misinterpretation | misuses / misrepresents the source chunks | same | same, except a pure abstention is not E13 (it becomes E12) | same |
| E14 Contextual Misalignment | response is correct but does not address the query | same | same | same |
| E15 Chronological Inconsistency | wrong temporal order / timeline | same | same | same |
| E16 Numerical Error | wrong calculation / quantity / number | same | same | same |

## Where we differ, and why

1. **E12 in MESEC is wider than the paper.** The paper's E12 says the response is *correct* but incomplete.
   An answer that only says "I do not have specific information" is not a correct answer, so under the
   paper's wording it is not E12 (the paper has no label for an unnecessary refusal; E9 is the opposite case).
   We follow the user's / annotators' definition (2026-12-07), which includes unnecessary abstention in E12, and
   the mtRAG annotators label these turns E12. Report this as an extension.
2. **E4 in MESEC** is decided at document level (gold docs retrieved < 50%), the rule the mtRAG annotators used,
   not fact level. Same meaning (the needed information was not retrieved), coarser measurement.
3. **E7 / E8 use count rules** (50% threshold, top-3 / rank-1). The paper gives only the meaning. Our E8 rule
   looks at where the relevant (gold) docs are ranked; it does not judge whether the higher-ranked chunks are
   irrelevant or misleading, which the paper's wording mentions. (An LLM check of that wording was tried on
   Raptor and was worse: 0 of 3 human E8.)
4. **Evidence rules everywhere** (quotes must exist in the original run; a fact must be in the generator's input
   before blaming the generator). These make labels stricter, not different in meaning.
5. **Labels per case.** SESEC picks one main label (Dragon Ball humans gave one); MESEC reports all labels (mtRAG
   humans gave a 2-of-3 multi-label set).

## What the paper text adds (read 2026-12-09)

- **E12 example in the paper:** the response "affirms the question's premise without analysing it". So a bare
  "Yes." that leaves out the reason is E12 in the paper's own sense: our E12 coverage check (v2) matches the paper.
  Only the *abstention* part of MESEC E12 (rule 1 above) is our extension.
- **Unnecessary abstention in the paper** appears only under E4: missed retrieval can make the generator give an
  incomplete answer, fabricate, or abstain unnecessarily. So when the info was NOT retrieved, the paper blames E4.
  Our E13 -> E12 rule fires only when the selected passages contain the info (the engine's E13 came from passages
  that contradict "no information"), i.e. not the E4 case. The paper has no label for "info was in the generator's
  context but it still refused"; E12 is our choice for it.
- **Error types may co-occur** (paper: "Error types are not mutually exclusive"). But the paper's human protocol is
  different from ours: annotators pick the **earliest faulty stage** and then one or more types **within that
  stage**. MESEC (and the mtRAG annotators) give labels from several stages at once, e.g. E4 + E12. Dragon Ball
  SESEC gives one main label. Report this protocol difference.
- **RAGEC's own stage rules** (paper Appendix B, read only as a summary, not verbatim): generator stage if more than
  half of the ground-truth chunks reach the generator; reranker stage if any retrieved ground-truth chunk is
  filtered out. These are RAGEC's thresholds, not part of the label definitions; our E4 (<50% of gold docs) and E7
  (>=50% of retrieved gold dropped) are our own thresholds.
- **Single-turn only:** the paper says "our study focuses on single-turn textual queries" and leaves multi-turn
  to future work. MESEC's history handling (resolved information need, history-caused failures mapped onto
  E4-E14) is our extension; the label meanings are kept.
