# Research-backed design: attributing RAG failures through diagnostic questions

Research checked on 2026-12-12. This is a proposed experiment, not an implemented
or evaluated V3. No model requests, GPU inference, original predictions, Gold
annotations or V2 thresholds were changed during this research.

## What the research supports

| Research | Verified method | What we can use | Boundary |
| --- | --- | --- | --- |
| [Leung et al., EACL 2026](https://aclanthology.org/2026.eacl-long.147/) | Defines E1–E16 and an error classification pipeline; section 4.3 describes irrelevant chunks ranked highly and misleading generation | Preserve the semantic mechanisms and the stage evidence required for E7/E8 | Their evaluator is not a demonstration that fresh follow-up Q&A alone identifies every cause |
| [Xie et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.301/) | Decomposes the user question into core/background/follow-up subquestions and evaluates coverage in retrieved text and responses | Prioritize essential requirements; compare where their answers survive | Coverage differences locate missing information, not necessarily the cause of a ranking error |
| [Q², Honovich et al., EMNLP 2021](https://aclanthology.org/2021.emnlp-main.619/) | Generates questions for response spans, answers them from grounding knowledge, and compares answer spans with NLI | Use one diagnostic question to compare the evaluated answer with original source support; check entity/relation rather than token overlap | Factual consistency evaluation, not a stage-attribution method |
| [QAGS, Wang et al., ACL 2020](https://aclanthology.org/2020.acl-main.450/) | Compares answers to generated questions when conditioned on the source versus a summary | Foundational example of using questions as probes of information consistency | Summarization experiments do not establish E1–E16 classification accuracy |
| [RAGChecker, Ru et al., NeurIPS 2024](https://arxiv.org/abs/2408.08067) | Claim entailment and modular metrics including context utilization and noise sensitivity; distinguishes wrong claims supported by relevant versus irrelevant chunks | Track which original evidence entails an original answer claim and whether that evidence serves the requested need | Its claim-based diagnostics are not the QG/intervention protocol proposed here and some metrics use reference answers |
| [When Failures Propagate, Pothuru et al., arXiv v2, 2026](https://arxiv.org/abs/2608.20627v2) | Injects certified faults, re-executes downstream trajectories and tests trace/coverage/counterfactual diagnosers | Evaluate localization using known interventions; separate recovery from identifying a cause | Agentic multi-hop benchmark; its active probes receive references and are oracle-assisted. Frozen-hop repair did not significantly outperform the judge in the reported depth-2 content experiment; no universal causal-repair guarantee |
| [LLM-as-an-Interviewer, Kim et al.](https://arxiv.org/abs/2412.10424) | Dynamic interviewer follow-ups evaluate additional behavior beyond a static response | Motivation for choosing the next test from previous observations | Interviewing performance is not evidence of correct E1–E16 attribution |

The relevant part of Leung et al. is the distinction between E7 (needed chunks
retrieved but not forwarded) and E8 (irrelevant high-ranked chunks forwarded and
misleading generation). Their Appendix B also contains their particular
reference-assisted stage heuristics. A taxonomy definition and one evaluator's
operational heuristic are different choices; V3 must state which is measured.

From the papers inspected here, there is no demonstrated off-the-shelf method
that turns arbitrary fresh follow-up answers into reliable attribution of all
16 labels. The design below is a synthesis and research hypothesis.

## Core change: question generation chooses a test

V2 largely follows:

```text
generate factual follow-up -> run a new retrieval/generation -> append Q&A -> classify
```

Proposed V3:

```text
resolve original intent and requirements
    -> identify competing failure mechanisms
    -> generate a discriminating factual question AND select an evidence scope
    -> compare evidence-grounded answers across immutable original snapshots
    -> optionally select one controlled context intervention
    -> record evidence for/against each mechanism, with provenance and uncertainty
    -> attribute only the mechanisms whose prerequisites are supported
```

Do not ask the RAG model "Is this E8?". Ask about the disputed fact, relation,
entity or omitted requirement. The attribution engine compares the resulting
observations against a predeclared taxonomy. A test may support more than one
mechanism, and absence of identification is an allowed result.

## Two complementary question families

**Requirement questions** originate in the user query/history before the current
failed answer is read. They cover the requested information, preserve named
concepts, and identify omissions or a different answered need. This adapts the
coverage idea of Xie et al.; optional/background facets stay optional.

**Claim-verification questions** originate in a material original-answer claim.
Use the same question to obtain an extractive/entailed answer from the original
answer and the actual original context, following the Q²/QAGS consistency idea.
Answer-only claims do not become user requirements for E9. An entailment check
is still fallible and requires human validation on development/held-out data.

Question metadata includes `requirement_id`, `claim_id` when applicable,
`competing_mechanisms`, `expected_discriminating_observations`, and the exact
origin of each target. The factual question sent to QA includes no expected
answer and no human failure label.

## Answer the same probe against original snapshots

For each generated question p, retain separate observations from:

| Snapshot | Contents | Purpose |
| --- | --- | --- |
| D | Original source documents when available | Check preservation before chunking |
| I | Original indexed chunks | Check whether needed content existed in searchable units |
| R | Original retrieved candidates before reranking | Check whether retrieval returned that content |
| C | Original final generator context, with order | Check whether selected content supplies or distracts from the requirement |
| A | Original evaluated answer | Extract what the original answer actually states or omits |

QA on a snapshot is a separate measurement task, not an unrestricted new search.
It must return exact supporting spans/IDs, or `not_found`/`unknown`, and distinguish
entailed deductions from directly stated facts. Returning no answer can reflect
QA-model error; it does not by itself prove that the snapshot cannot answer.
Use scoped review and sufficient trace completeness before claiming absence.

Fresh retrieval is an optional discovery action. Label its output as new evidence.
If it discovers a useful passage, verify whether that passage/content existed in
the original I/R/C. Finding it now does not prove it was historically retrieved,
nor does a failed new search prove corpus-wide unanswerability.

Do not run every snapshot for every question. Select the scopes that discriminate
the active hypotheses, starting with a small paired comparison; expand only when
the result leaves a material distinction unresolved. Keep QA executions isolated
enough that an answer from one snapshot is not presented as support from another.
Account for these executions explicitly within the experimental call/token budget.

## E8: evidence package and controlled test

Require the following observations for an original-run E8 claim:

1. An actual reranking/selection trace shows which passage entered the final
   context and its rank. Verify that a reranker really operated.
2. A requirement/claim probe establishes that the selected passage concerns a
   different entity, relation or requested aspect, using its text rather than
   document membership. Partial or supporting relevance is allowed.
3. The original wrong assertion is linked to that misleading text, or the
   passage's distraction effect is supported by a controlled test.
4. A causal claim about its effect is stronger when the original question is
   re-evaluated under a narrowly changed context while other settings are fixed.

Keep separate `observed_reranking_issue`, `answer_evidence_link`,
`counterfactual_effect_supported` and `not_identifiable`. A low numeric context
precision is a symptom; it is not by itself proof that it caused the wrong answer.

For suspected distractor d, use the ORIGINAL user question q0 and original
history h0 for the intervention:

```text
baseline:       G(q0, h0, original C)
remove d:       G(q0, h0, C without d)
control:        G(q0, h0, matched context manipulation unrelated to the suspect)
```

Use the same generator/version, system prompt, generation settings and stopping
rules; turn off new retrieval for this comparison. Preserve useful evidence,
track token budget and ordering, include matched removal/replacement controls,
and repeat enough to assess stochastic variation. A one-off answer change can
reflect position/length effects or sampling rather than the alleged mechanism.

If a reranking-only repair is tested, reorder/select ONLY from R, with the same
context budget. Adding a newly discovered document simultaneously changes
retrieval and selection, so it does not isolate reranking.

If d also contains essential correct content, deleting the whole passage is
confounded. A span removal can test sensitivity to that text, but does not by
itself establish that the reranker should have dropped the whole mixed passage.
Distinguish mixed-chunk noise, E8 selection, and E13 misuse.

If the exact original generator/context cannot be replayed, report conditional
evidence for the current replay system, rather than certify the historical cause.
Baseline-replay failure or version drift is a recorded limitation.

### Fictional example

The original request asks for Company A's revenue. Original C contains a correct
Company A passage and a highly ranked passage about Company B. The answer copies
Company B's number as Company A's.

- Generate a probe for the entity associated with the disputed number.
- Extract its answer separately from A and from each original context passage.
- Verify the original ranking that forwarded the Company B passage.
- Re-evaluate q0 with only that suspect passage removed, preserving Company A's
  evidence; compare against controls and the reproduced baseline.

The incorrect entity binding supports E13. The reranking trace, irrelevant
selected passage and supported distraction effect can additionally support E8.
A question that merely obtains Company A's correct revenue through a new search
does not establish either historical mechanism on its own.

## How the same design applies across E1–E16

The mappings below are proposed tests, not claims that the cited papers validate
these exact labels or every intervention.

| Label | Generated diagnostic target | Additional evidence needed for attribution |
| --- | --- | --- |
| E1 Overchunking | Fact or relation whose interpretation depends on neighboring text | Original source and chunk boundaries; show lost/incomplete meaning and test joined original neighboring text, with controls |
| E2 Underchunking | Requested fact versus unrelated subjects mixed into one chunk | Original chunk/source composition; isolate useful text while preserving the needed facts; distinguish chunk mixing from selection noise |
| E3 Context mismatch | Name/reference/link separated from its antecedent | Exact source relation and split boundaries; verify a context-link repair without inventing missing information |
| E4 Missed retrieval | Essential fact available in I but absent from R | Confirm original index availability and complete retrieved pool; new-search success alone is insufficient |
| E5 Low relevance | Whether retrieved material establishes the requested fact | Requirement-specific relevance findings across R; distinguish loose topical overlap from the absence of one reference ID |
| E6 Semantic drift | Entity/time/relation that similar keywords incorrectly bind | Original intent, exact mismatched retrieved text and retrieval trace; test reformulation only as a new scoped experiment |
| E7 Low recall | Essential fact answerable from R but lost from C | Before/after ranking and semantic support; a reranking-only repair draws from R, with redundancy and equivalent evidence checked |
| E8 Low precision | Wrong information taken from selected irrelevant content | Original reranker selection, probe-based relevance/claim link and, for stronger causal attribution, controlled removal/reordering |
| E9 Abstention failure | Whether an actual required aspect is answerable and whether A acknowledges its absence | Declare corpus-scoped versus generator-context-scoped policy; no inference of corpus absence from QA/search failure |
| E10 Fabrication | Unsupported factual assertion in A | Compare answer-claim probes with all actual permitted original support; optional claims are not required aspects |
| E11 Parametric overreliance | Whether answer behavior resists contradictory supplied evidence | Controlled closed-book/context conditions may measure evidence reliance, but Q&A alone does not reveal the internal origin of a fact; retain uncertainty without additional evidence |
| E12 Incomplete answer | Essential requested facet missing from A despite usable support in C | Requirement provenance, original supporting span/deduction and verified omission; settle total-omission/refusal taxonomy separately |
| E13 Misinterpretation | Who/what/date/role a supplied fact actually describes | Exact source versus answer binding; verify the conflicting interpretation rather than assume a different wording is wrong |
| E14 Contextual misalignment | Requested relation/operation versus what A actually answers | Shared intent/history anchors; compare requested and answered needs, with uncertainty for genuinely ambiguous scope |
| E15 Chronology | Event-date/ordering relation | Original timeline premises; distinguish wrong entity/event binding from an actual timeline error |
| E16 Numerical error | Operands, units, denominator or conversion | Original supplied numbers and independent calculation; an unsupported number alone does not establish arithmetic misuse |

The question selects the diagnostic target; original records establish the stage
and scope. Without original chunks or a reranker trace, some stage claims remain
unidentifiable. Do not force all 16 labels to be recoverable through a black-box
fresh-retrieval interface.

## Minimal observation contract

```json
{
  "probe_id": "p1",
  "requirement_id": "R1",
  "question": "one neutral factual question",
  "competing_mechanisms": ["misleading_selected_evidence", "generator_misuse"],
  "observations": [
    {"scope": "original_context", "snapshot_hash": "...", "answer": "...",
     "support_spans": [{"item_id": "actual chunk ID", "quote": "exact text"}],
     "status": "supported"}
  ],
  "intervention": {
    "kind": "remove_suspect_passage",
    "original_question_unchanged": true,
    "fresh_retrieval": false,
    "changed_item_ids": [],
    "preserved_support_ids": [],
    "baseline_reproduced": null,
    "controls": [],
    "repeat_results": []
  },
  "attribution_status": "not_identifiable",
  "limitations": []
}
```

`null` baseline reproduction is not success; empty evidence lists do not satisfy
a label prerequisite. Each observation includes the frozen snapshot hash and
actual execution identity. Human failure labels remain evaluation-only.

## Evaluate whether QG contributes, rather than changing the whole pipeline

Use identical original traces, taxonomy, generator, evidence verifier and
classifier across experimental arms. Evaluate:

- B0: original-record diagnosis.
- B1: fixed/static diagnostic questions with a declared call/token budget.
- B2: adaptive questions selected from previous observations under the same budget.
- Independently compare observation-only versus intervention-enabled diagnosis.

If only B2 receives interventions, improvements are a combined-method effect,
not isolated evidence that dynamic wording is superior. If reference answers or
documents are available in an offline/oracle-assisted protocol, state that fact
and keep equivalent access across relevant arms; do not pass human E-labels to QG.

Start with saved-trace scoped QA and explicit claim/requirement links. Add native
generator interventions only for unresolved competing mechanisms. Keep the
one-to-six interview budget, but report total QA, verification and intervention
calls separately: one generated question can require several executions.

Measure per-label precision/recall, unknown/identifiability coverage, false
attribution on unaffected controls, attribution among propagated injected faults,
answer recovery as a separate metric, and cost per correct diagnosis.
Use the current 16 cases for development, not a claimed held-out improvement.
Add independently verified injected faults plus clean, resistant and ambiguous
negative cases, then evaluate on unseen cases and report uncertainty.

For multi-label human Gold, evaluate supported labels and primary attribution
separately. A certified injected stage is a localization target, not proof that
no additional downstream semantic error appeared. Keep that distinction visible
when comparing synthetic interventions against the project's multi-label results.

Implementing this protocol requires a new experiment version and cache namespace.
It must not overwrite V2 or silently reinterpret its already-published scores.
