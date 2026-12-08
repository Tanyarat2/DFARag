# Phase 1.5: semantic support verification

This is an explicit diagnostic tracing option. Phase 1 mapping/tracing and the
normal classifier retain their default behavior. E4/E7/E8 policies, E9,
generation-label rules, main selection, official RAGChecker, and gold-blind
question generation are unchanged.

```python
trace, audit = trace_facts(
    runner, case, phase1_facts,
    verification_mode="semantic",
    proposed_trace=saved_phase1_trace,  # optional: compare the exact old sets
)
```

`build_fact_map(..., mapping_mode="support_sets")` remains the Phase 1 extractor.
The semantic option combines review and stage tracing in its existing assessment
call; it does not add a routine third verification call. Rechecking an archived
map/trace uses one request, with at most one correction under `max_passes=2`.

The verifier receives the same question/history/aspects, every proposed set, its
actual cited records, all saved retrieval/context/history records, and relevant
indexed counterparts. Unused reference/index records are explicitly listed as
uninspected; their absence cannot be inferred. No new retrieval, reranking or RAG
generation is performed. Expected answers and previous explanations are claims
to check, not proof. Gold failure labels and RAG answers are not provided.

For each OR alternative independently, the existing tracing model assesses:

- Every component, with immutable source span IDs, actual source meaning, and an
  explanation of the target/source comparison.
- Whether the evidence supplies requested answer information (`answer_bearing`),
  rather than merely identifying the person, topic or background.
- Entity, time, date, quantity, unit, relationship, modality and scope dimensions.
- Whether the entire AND combination establishes the target relationship.
- Supported, partial, unsupported or unresolved status and remaining gaps.

The dimension-applicability rules request checks; they never infer entailment
from words or numbers. Paraphrases and valid cross-passage inference remain
allowed. Python resolves span selections to exact source text and prevents
borrowing another alternative's or stage's evidence.

Only a structurally valid set with all required components/dimensions and the
combined relation entailed can establish `present`. Partial support needs actual
answer-bearing evidence. An unsupported or protocol-invalid alternative does not
invalidate a separate accepted alternative. Valid alternatives are retained even
if the model's stage summary overlooks them. Repaired stage sets need the same
full review. Unused proof members can be removed, but semantic minimality is not
guaranteed.

Original inputs/results are never mutated. Existing trace fields remain;
diagnostic additions include `candidate_reviews`, `verified_fact_map`,
`rejected_support_sets`, original map errors and the verification method. Each
accepted set retains its grounded review. Old source-map formatting errors do not
silently override a newly proven stage set; those errors remain in the audit.
Frozen test probes cannot directly establish stage coverage.

If a review explicitly cites another record from the same saved stage, the
original narrower set stays rejected. A separately named repaired alternative
may include that cited record, but only if its complete review then passes.
Cross-stage/source borrowing is never repaired this way. Added references and the
original rejection remain visible, and no additional model call is made.

A failed correction response cannot erase an earlier independently valid review
when the later response contains no review for that candidate. Recovery uses the
saved replies without inference; an explicitly supplied later negative or invalid
review is never replaced by an earlier positive one.

This is a **grounded model review**, not an independent semantic oracle. Python
validates evidence provenance and decision consistency, not the truth of an LLM's
interpretation. `semantic_correctness_verified` remains false. Semantic mistakes,
overly conservative judgments, and false rejections are evaluated explicitly.

Request/policy version: `phase1_5_semantic_trace_v4` /
`existing_trace_grounded_semantic_review_v4`. Earlier pilot versions and all
Phase 1 results are retained in separate output directories. Additional token
cost and bounded correction calls must be measured; a separate verifier is not
enabled by default.

Model-visible candidates use opaque IDs only. Descriptive probe/set names and
reference verdicts are evaluator-only and excluded from the prompt. Earlier
development runs with descriptive probe names are not used as final accuracy
evidence.

Valid derivations are permitted: a total need not appear literally if all distinct
members and their counting scope are grounded. The same applies to arithmetic
and relative dates with grounded premises. This does not permit an invented
relationship or conversion. Genuine counting ambiguity must identify the missing
assumption or conflicting member explicitly.
