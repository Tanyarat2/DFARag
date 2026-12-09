# Classification components

For the configured staged engine, start at `pipeline/staged.py`
(`StagedFailureClassifier.classify`). `pipeline/classifier.py` serves the legacy
engine. Each folder also has a README explaining its files.

| Folder | What it does | Main files |
|---|---|---|
| `pipeline/` | Runs the workflow and adapts dataset records | `classifier.py`, `record_classifier.py` |
| `answerability/` | Computes E9 from gold/RAG answers; separately validates generator sufficiency | `assessor.py`, `generator_input.py` |
| `prompts/` | Builds model prompts | `constructor.py` |
| `taxonomy/` | Defines E1–E16, stages and overlap rules | `labels.py` |
| `evidence/` | Prepares evidence and tracks actual text availability | `preparation.py`, `assessment.py`, `availability.py` |
| `validation/` | Checks citations, prerequisites and deterministic rules | `validator.py` |
| `review/` | Plans and applies bounded reviews | `workflow.py`, `output.py` |
| `data/` | Loads dataset rows and stores conversations/turns | `input_record.py`, `case_io.py`, `models.py` |
| `reporting/` | Builds and saves results/audits | `report.py`, `result.py`, `storage.py` |
| `api/` | Calls model APIs and manages request caches | `client.py` |
| `configuration/` | Reads YAML settings and CLI overrides | `config.py` |

Public imports remain short and stable:

```python
from error_classification.evidence_staged_method import (
    FailureClassifier, Conversation, ConversationTurn,
    InputRecord, EvidenceFirstFailureClassifier, save_classification_result,
)
```

Question generation is restored separately at `../../questiongeneration/`.

## Answerability and E9

For mtRAG, `metadata_first_abstention_v3` verifies the current task's explicit
`ANSWERABLE`, `UNANSWERABLE`, or `PARTIAL` annotation against supplied local original
generation-task exports. `--answerability-tasks` names those sources independently
of previous-reference recovery. Case/turn/domain, full user-question prefix, current
reference, original metadata and source hashes must match. Missing/invalid/unverified
metadata is distinct from verified answerability. An exact legacy sentinel remains
a fallback when mtRAG metadata is missing; arbitrary nonempty mtRAG prose is never
assumed answerable. Conflicting signals or partial status leave whole-question E9
unknown. No semantic answerability model stage is introduced.

Dataset unanswerability does not prove complete-corpus absence, retrieved-context
insufficiency or selected-context insufficiency. It permits a separate response
assessment; it never automatically assigns E9. The existing call now receives the
original question, native recorded dialogue and separately identified exposed
history. C can also use its existing resolved intent. A has no new resolver or
recovered references. The response model receives no current gold, documents,
answerability metadata or human failure labels. It assesses the whole response,
entity scope, qualification adequacy and retraction with exact response quotes.
Clearly separated background with adequate abstention can pass. A substantive
answer with an inadequate relevant caveat can fail. Mixed signals stay unknown.
Clarification is represented as abstained plus response_relation=clarification.

Legacy single-turn datasets retain `gold_answer_abstention_v2`, the documented
sentinel convention, original answer-only prompt and output contract. This
compatibility branch is not used to recompute mtRAG E9. Both A and C use v3 on
mtRAG. Historical result files and caches are preserved.

`answerability_assessment.answerability_basis` records source, original value,
provenance, fallback and conflict/uncertainty. The authoritative validator rechecks
current metadata and question-context bindings; `derive_e9` consumes that consistent
assessment rather than re-running the obsolete string test. Changed/missing source
files invalidate metadata verification. Derived record integrity includes policy,
metadata/provenance, original gold/answer and response-context fingerprint.
Actual generator sufficiency remains separate for E10–E16. No new independent
ambiguity trigger or proof-of-falsity requirement is added. These are operational
limits compared with the paper. Model behavior interpretation remains unverified
by mechanical citation checks. See [E9_POLICY.md](E9_POLICY.md).

## Document thresholds

- E4: initial retrieval must cover every essential answer aspect. Equivalent evidence from other documents and complementary passages count. A missing aspect establishes E4 only with actual indexed support and complete initial-retrieval absence evidence. Unverified evidence is unknown; `no_source_support` does not establish E4. Annotated gold-chunk IDs are a separate recall diagnostic, not mandatory answer evidence.
- E7: at least 50% of distinct retrieved gold documents are lost after reranking.
- E8: fewer than two distinct retrieved gold documents occur in the top three
  entries of the ordered five-result reranking output.

`pipeline_diagnostics` and `pipeline_failures` record these findings separately
from answer quality and causal primary selection. With only one gold document,
the configured E8 requirement cannot be satisfied; this is retained explicitly.

## Results and request counts

The staged E4 decision reuses its existing essential map and stage trace, with no
extra model call. The legacy engine uses its existing semantic retrieval assessor
also for annotated inputs; this can add one request plus at most one repair
compared with the obsolete gold-ID shortcut. `gold_supporting_excerpt_matches`
and indexed flags remain offline diagnostic data. Their recall counts are saved
in `retrieval_evidence_assessment.gold_chunk_recall`; diagnostic errors or missing
gold IDs do not override verified essential coverage. Unknown sources or coverage
leave E4 unresolved; absent source/index answer support does not prove a retrieval
miss. E9 behavior is unchanged. Detection remains distinct from causal primacy.

`model_prediction` preserves model proposals, `validation` records checks and
origins, and `final_attribution` shows selected labels or unresolved status.
Missing evidence or no accepted label does not mean the answer is correct.
Historical result files are not rewritten.

E9 adds no request when effective answerability is answerable or unresolved.
Verified unanswerability uses one behavior request with at most one correction. `answerability_requests` counts
only these gold/RAG requests; generator assessment requests are separate.

Legacy attribution uses one initial request and at most one review plus one
review-format correction; E9 can add two requests and semantic E4 assessment
can add two requests. Gold annotations no longer bypass semantic E4 assessment.
The staged engine uses six evidence/stage phases, followed by a final primary
comparison when eligible findings exist: normally seven requests, or eight with
an E9 behavior request. With `max_passes: 2`, all phase corrections can bring this
to sixteen. Counts exclude transport retries and account for cache reuse separately.
`primary_selection_requests`, `primary_selection_audit`, `stage_audit`, and
`total_model_requests` expose the workflow. Independent findings and E9 remain
unchanged when the causal primary is unresolved. E7/E8 metrics alone do not establish
causality; causal selection also requires linked essential-fact loss.

When exactly one failure label is accepted, the staged engine assigns it as
main automatically and skips the final model comparison. This uses the complete
accepted set before export limits, excludes separate metric-only diagnostics,
and preserves remaining validation issues. `primary_selection.selection_policy`
records `single_accepted_label_main_v1`; the assignment does not add causal proof.

See the parent README for dataset input, runner, gold review, viewer and tests.

## Dataset-record API

Record loading and result saving are part of this same package:

```python
from error_classification.evidence_staged_method import (
    InputRecord, EvidenceFirstFailureClassifier, save_classification_result,
)
from error_classification.evidence_staged_method.api.client import ClassifierRunner

records = InputRecord.load_jsonl("/path/to/annotations.jsonl")
runner = ClassifierRunner(model="gpt-4o-mini", type_examples=[], coverage_examples=[])
try:
    classifier = EvidenceFirstFailureClassifier(runner, max_passes=2, max_failures=16)
    result = classifier.classify_record(records[0])
    save_classification_result(result, "/path/to/results/first_record.json")
finally:
    runner.client.close()
```

Use `FailureClassifier` directly for prepared case dictionaries or conversations.
Both interfaces call the same engine. The former separate adapter folder has
been merged here; update imports to `error_classification.evidence_staged_method`.

## Independent selection across stages

The stage-specific design is adapted from the sibling project's
`autoeval/errorclassification/error_prompts.py` (`MultiStagePromptConstructor`).
Unlike its `suggested_stage` routing, every stage is assessed; an upstream finding
does not stop reranking or generation assessment. The original project remains
unchanged and is not required as an import dependency.

Both engines now export:

- `selected_stages`: every stage with independently supported findings.
- `failures_by_stage`: all supported codes grouped by the four stages.
- `all_supported_failures`: supported semantic labels plus computed E4/E7/E8 findings.
- `stage_explanations`: reasons and evidence/provenance by stage and code.

`primary_failure` is a separate causal assessment. `max_failures` only controls
the compatible `failures` label export; it does not discard independent stage
findings. E7/E8 retain their configured document thresholds and remain explicitly
identified as pipeline diagnostics, not automatic causal explanations.

The record adapter now defaults to `engine="staged", max_failures=16`, and accepts
`engine="legacy"` or `engine="staged"`. To use the borrowed stage-specific flow:

```python
classifier = EvidenceFirstFailureClassifier(model, engine="staged", max_failures=16)
result = classifier.classify_record(record)
print(result.prediction["selected_stages"])
print(result.prediction["failures_by_stage"])
```

Staged generation first maps atomic claims to actual generator passages in a
separate request that sees neither gold answers nor failure labels. It records
exact answer spans and supporting/contradicting source quotes by selecting existing
passage IDs. Python resolves the actual source text and chunk references, and
checks for skipped negative assertions and date/number occurrences. The next request
judges source application and question relevance for the frozen claim IDs.
Case-insensitive answer-quote matching is a fallback after exact matching. It
restores the exact original text and character offsets before citation validation,
preserves the model's proposed quote for audit, and still rejects changed wording.
Source-mapping reasons may be empty. Acceptance depends on the actual source
records and subsequent application/relevance judgments, so a missing preliminary
explanation alone does not block E10/E13/E14.
It can add counterevidence from existing generator passages when the source
proposal missed a contradiction. The initial proposal stays visible; an actual
source quote plus a demonstrated mismatch is still required for E13.
Misuse judgments selecting shared fact IDs can reuse those facts' actual
generator-trace citations; gold-only evidence cannot supply this connection.
Python maps validated no-source claims to E10, source-fact misuse to E13, and
correctly sourced/applied facts substituting a different information need to E14.
Correct relevant facts and harmless extra background receive none of these.
No-source judgments require complete generator input inspection; unresolved
mapping does not produce E10/E13/E14. Distinct essential omissions with supplied
support can establish E12. Wrong
replacement answers are not also counted as omissions of the same aspect.
Claim/omission records and validation errors are saved in
`generation_claim_assessment` and `answer_source_map`; source phrase matches trigger repair rather than
being automatically called fabrication or misinterpretation. Semantic judgments
remain fallible and need evidence review.

## Experimental independent assertion verification

`evidence/claim_entailment.py` adapts the separation of claim extraction and
entailment checking described in [RAGChecker, Sections 3.2–3.3](https://arxiv.org/pdf/2408.08067).
It uses the existing model client; it does not install RAGChecker/RefChecker or
reproduce that paper's model setup, metrics, or complete evaluation framework.

This feature is **disabled by default**. The frozen pilot in
`result/error_classification/claim_verification_pilot_20261112` found reference
inclusion changing from 4/7 to 2/7 for Mini and 5/7 to 6/7 for Luna. Mini also
introduced a false E13 by reading “one year” as “one instance.” Both models emitted
no generation labels on four synthetic correct-answer controls, but Mini left
one control unresolved. Case 2278 remains an unscored ambiguity diagnostic.
These are small, single-trial comparisons with provisional references.

Opt in through YAML:

```yaml
error_classification:
  engine: staged
  verify_claims: true
```

Or use `--verify-claims` / `--no-verify-claims` with
`python -m experiments.run_document_threshold_pilot`.
Python callers can set `StagedFailureClassifier(runner, verify_claims=True)` or
`EvidenceFirstFailureClassifier(model, engine="staged", verify_claims=True)`.
Legacy mode rejects enabling the option.

Enabled workflow:

1. Keep the existing answer-source mapping and validated claim IDs.
2. For each valid mapped assertion, send a separate request containing its exact
   answer span, sentence context, question, and all actual generator passages.
   Exclude gold answers, reference-company titles, prior source interpretations
   and proposed failure labels. The context resolves the selected assertion's
   bindings; it must not be used to replace the assertion with a different claim.
3. Retain `supported`, `contradicted`, `not_established`, `uncertain`, and
   `question_premise` separately. Actual passage IDs and inspection scope are
   validated. Multi-chunk support and faithful paraphrases are allowed.
4. Supply these records to the generation judgment. A consistency gate opens
   review when its proposed semantic verdict contradicts a completed checker
   verdict. Unknown is allowed; non-entailment does not automatically create
   E10/E13. Existing mechanism/evidence rules still derive E-codes.
5. Save `claim_verification`, `claim_verification_enabled`,
   `claim_verification_requests`, audit entries and a separate validation group.

The verifier is a model judgment, not an independent semantic oracle. An incorrect
supported verdict can block a valid misuse diagnosis. Poorly selected answer
fragments can also mislead it. The pilot's failures are preserved in
`change_review.json`; do not describe clear structural checks as verified meaning.
Each valid assertion adds one request with at most one correction, increasing
latency and cost. E4 coverage, E9 answerability and main-selection rules are unchanged.

The pilot freezes upstream and source-map replies within each model. Its seven
scored cases are 4771, 4552, 2388, 3677, 2639, 4524 and 4602. The final three are
additional transfer cases; known regression cases are not presented as unseen.
Changes include both verification and accompanying generation instructions, so a
gain cannot be attributed to the checker alone. Exact tested source snapshots are
saved. Delivery only changes rollout/configuration wiring, adds an enabled flag,
and makes the experiment opt in explicitly; enabled-path prompts remain the same.

## Official RAGChecker package integration

The **official package** is a different optional path from the earlier custom
`verify_claims` experiment. Use `official_ragchecker: true` with
`verify_claims: false`, from `.venvs/ragchecker-official` (the dedicated
official YAML was removed on 2026-11-30 because it was never used).
The CLI accepts `--official-ragchecker`; the Python APIs accept
`official_ragchecker=True`.

`evidence/official_ragchecker.py` calls the installed official RAGChecker and
RefChecker extractor, checker, parsers and metrics. It validates the actual active
files against pinned official source commits. The supported custom LLM callback
only supplies our API connection, caching and explicit transport settings; it
does not replace official prompts or algorithms.

Native output is retained in `official_ragchecker.native_result`; our E1–E16
classification remains separate. Native triplets and entailment labels are
additional evidence for the existing E-code mapper, which still verifies actual
answer spans and generator citations. There is no hard checker veto or automatic
Neutral-to-E10/E13 mapping. E4 and E9 retain their configured rules. See
[`optional/README.md`](../optional/README.md) for installation, exact source
versions, model/transport differences, input scope and preserved outputs.
