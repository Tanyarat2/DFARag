# Phase 1: independent essential-aspect and support-set mapping

This is an opt-in mapping experiment. The normal staged classifier still calls
the legacy fact map and trace. E1–E16, E4/E7/E8 policies, E9, generation checks,
primary selection, official RAGChecker, and diagnostic question generation are
unchanged. Phase 1 outputs must not be used as failure-label inputs.

## Entry points

```python
from error_classification.evidence_staged_method.evidence.fact_map import (
    build_fact_map, trace_facts,
)

facts, map_audit = build_fact_map(
    runner, case, max_passes=2, mapping_mode="support_sets",
)
trace, trace_audit = trace_facts(runner, case, facts, max_passes=2)
```

The existing runner, citation catalog, saved-stage completeness checks, audit
records, and bounded correction mechanism are reused. `trace_facts` recognises
the new map's policy identifier. Default `mapping_mode="legacy"` retains the
previous prompts and behaviour. `retrieval_from_trace` rejects Phase 1 maps to
prevent accidental changes to E4.

Version identifiers:

- Map policy: `essential_aspects_sufficient_sets_v4`.
- Trace policy: `essential_aspect_stage_support_sets_v5`.
- Request/cache stages: `phase1_essential_support_map_v4` and
  `phase1_essential_support_trace_v5`.

## Meaning of the records

Each essential aspect has a stable `fact_id` (also exported as `aspect_id`), a
question-based essentialness reason, an expected answer or null, the necessary
qualifiers, and proof components. Components are requirements for establishing
the aspect; they do not necessarily require a separate item in the final answer.
For example, establishing a count may need evidence of four distinct actions
even when the requested answer is just the count.

Optional, redundant and ambiguous reference details are recorded separately in
`excluded_details`. The model is asked to consolidate semantic equivalents.
The normalizer additionally merges exact normalized duplicate aspects only when
their expected answer, qualifiers and component descriptions agree. It retains
aliases and alternative support sets. It does not pretend that string similarity
can establish arbitrary semantic equivalence.

Support sets are OR alternatives. All members of one set are jointly required:

```text
support_sets = [[chunk_4], [chunk_6, chunk_7]]
coverage = chunk_4 OR (chunk_6 AND chunk_7)
```

Models select immutable passage IDs; Python restores their actual saved text.
Actual records include passage IDs, exact quotes, passage contributions, proofs
for every component and non-null qualifier, and combined sufficiency/minimality
explanations. Different documents can support equivalent facts. A document's
gold membership never establishes support.

Every indexed/retrieval/generator trace records its own sets and `established_by`
set IDs. Stage sets can link back to map set IDs, or cite another equivalent
combination actually observed at that stage. Evidence from source/index records
cannot be borrowed to prove generator presence. No exact-quote coverage override
is used in this mode.

## Coverage and validation limits

- `present`: at least one complete justified sufficient set passes integrity and
  proof-completeness validation.
- `partial`: actual saved passages contribute only part of the required support.
- `missing`: known support is not established in a complete, fully inspected saved
  stage collection, with no partial support identified.
- `unresolved`: incomplete records, invalid proof records, uncertain semantics,
  unknown support, or incomplete inspection prevent a conclusion.

An incomplete log can still establish positive support. It cannot establish
absence. A reference-only index subset is never treated as the whole index.
Conflicting duplicate record IDs are excluded from the evidence catalog and
reported for review.

Integrity validation checks quotes, IDs, stage boundaries, component/qualifier
proof coverage and consistency. The model proposes semantic sufficiency and
minimality. Python does **not** independently prove entailment or minimality;
`semantic_correctness_verified` remains false. A plausible but false semantic
explanation may pass the structural contract and needs passage-level review.

## Historical independent pilot

The standalone pilot runner was retired from the active package. Its original
source is preserved at the project-root path
`legacy/failure_classification_retired_experiments_20261115/run_phase1_support_mapping.py`.
Consult that archive's README before reproducing an old experiment. The mapping
and tracing API documented above remains available in the maintained method.

The historical pilot uses saved cases 4552, 3677 and 4771 plus six controlled snapshots.
Expectations and input hashes are saved before inference. The script runs only
mapping and tracing; it performs no retrieval, reranking, RAG generation, failure
classification, or diagnostic question generation. Each run preserves source
snapshots, model/cache settings, raw replies, validation errors, usage and latency.

The default classifier incurs zero additional requests. Running the independent
pilot normally uses two assessment requests per case, with at most one correction
per assessment. Token use can increase because proofs are more detailed. No
failure-classification accuracy improvement is claimed by this experiment.
