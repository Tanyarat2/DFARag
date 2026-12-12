# B2 question generation and code guide

The pilot script runs V3 on the RAG_N development sample. The saved-context
CLI remains available to reproduce earlier experiments.

## Run and data flow

```powershell
& .\Question_generation\B2\run_pilot.ps1 -RagAdapters path/to/adapters.json
```

The script selects a new output folder, runs V3 with a six-question ceiling,
checks that each selected interview completed, and invokes matched MESEC B2 and B0.
The adapter JSON maps Vector_N, Raptor_N, HippoRag_N and SelfRAG_N to importable
Python functions in module:function format. Each function receives source_run,
case_id, domain, question, original_question, original_answer, history and
previous_turns as keyword arguments. It also receives mode and generation_context.
In mode=frozen, invoke the original generator with exactly the supplied passages
and return fresh_retrieval=false. A Luna reviewer checks the answer and decides
stop, inspect_original_trace, or fresh_retrieval. The last action invokes mode=fresh
against the source domain index with the same question and pre-probe history.
Return pipeline_metadata containing generator_model, generator_revision,
generation_config and index_revision. These settings must agree across both modes.
Return source_run, fresh_retrieval, answer, abstained, and
the retrieved_candidates and generation_context lists with chunk_id and text.
The Python V3 CLI defaults to four questions unless `--max-questions`
is supplied. A ceiling permits early stopping.

```mermaid
flowchart TD
    A[Failure_data original turn] --> B[Allowlist question, answer, history and original traces]
    B --> C[Planner chooses one unresolved claim or requirement]
    C --> D[Validate draft and independently review question]
    D -->|Reject| C
    D -->|Accept| E[Answer from original selected passages]
    E --> F[Verify claims and exact citations]
    F -->|A distinct factual uncertainty remains| C
    F -->|Stop or reach budget| G[Three-stage original-trace ledger]
    B --> G
    G --> H[MESEC with verified probes and ledger]
    H --> I[Offline comparison with human annotations]
```

## What each model sees

| Role | Inputs and purpose |
| --- | --- |
| Planner | Original question, answer, history, selected passages, previous probes and their verification. V3 also receives the recorded original trace under its version-specific access rules. Choose a factual uncertainty. |
| Question reviewer | Proposed question, diagnostic plan, preceding replies and relevant evidence. Check relevance, neutrality, novelty, scope and stopping. |
| Answerer | Original selected passages plus conversation/probe observations for interpretation. Answer with passage quotes and scoped limitations. This is an analyst answer over saved context. |
| Verifier | Diagnostic question, answer and supplied passage collections. Assess each material claim and exact citations. |
| Ledger analyzer | Original traces and verified interview observations. Connect findings to Retrieval, Reranking and Generation with supporting evidence. |
| MESEC classifier | A native Failure_data case plus the B2 adapter's diagnostic supplement. B0 removes that supplement. |
| Offline evaluator | Saved predictions and majority human annotation. Compute label agreement. |

Human per-turn E labels are excluded from question generation. Development case
selection was annotation-informed, so this eight-case pilot is a development set.
The classifier's native reference access is determined by the MESEC case builder.
The optional legacy classifier has different rules and must be identified in reports.

## How a question is selected

1. Resolve the requested entity, time, operation and relation using recorded history.
2. Inspect the original answer for required omissions, unsupported factual claims,
   misinterpretations, intent shifts, abstention and temporal/numerical claims.
3. Select one unresolved facet. Anchor it to an exact original question/answer quote.
4. Describe at least two factual competing explanations and the new evidence sought.
5. Ask a neutral, independently answerable question. Preserve units and constraints.
6. Review the candidate. Revise rejected drafts within bounded retries.
7. Save an accepted pending question before calling the answer model.

V3's `diagnostic_plan` records `original_target`, `issue_type`,
`competing_hypotheses`, `unresolved`, `expected_new_evidence` and `decision_change`.
The draft validator enforces the schema and exact anchor. The reviewer judges
semantic quality. Valid JSON and a matching anchor do not prove diagnostic value.

## Branching after a reply

| Observation | Next action and limitation |
| --- | --- |
| Supported reply resolves the current factual distinction | Inspect other original facets. Stop if none remains. |
| Reply conflicts with a passage or changes subject/operation | Ask about the exact disputed relation if another probe can settle it. |
| Reply abstains and an unexamined relevant fact could answer part of the request | Ask a bounded refinement or decomposition. State what new evidence it could add. |
| Repeated requests produce the same unavailable fact | Pivot to a distinct answerable mechanism or inspect original logs. |
| Reply names an alternative method | Distinguish required, permitted and sufficient conditions. Optional availability is a separate question. |
| A passage discusses life but the request concerns human habitation | Inspect whether any evidence bridges that scope. Related background alone does not establish a required omission. |
| A numerical claim differs | Separate components, units, periods and aggregation before drawing a conclusion. |
| Only original passage selection is uncertain | Compare recorded candidate and selected membership directly. |

Current prompts cap repeated probes of the same unsupported pattern, discourage
forced choices and invented omissions, and require investigation of remaining
clarifiable temporal or intent facets before an early stop. These are design
heuristics. They are assessed against development outputs and need held-out validation.

## Reading answers and attributing failures

The answerer returns `answer`, `abstained` and exact passage `evidence`.
Partial evidence should produce the supported fact followed by its precise limit.
Silence about an object does not establish a real-world negative about that object.
Quoted entities, conditions, actions and times must belong to the same relation.

The verifier assigns `supported`, `contradicted` or `insufficient_evidence` to
claims and lists unresolved uncertainties. Exact-substring checks reject fabricated
citations. Entailment and relevance still depend on model judgments. An error in
a follow-up is evidence about that follow-up's behavior and needs separate proof
before assigning a failure to the original answer.

| Stage | Original evidence needed | Possible annotation checks |
| --- | --- | --- |
| Retrieval | Actual retrieval query, complete candidate set, evidence of indexed availability when claiming a miss | E4 missing indexed support, E5 relevance, E6 meaning mismatch |
| Reranking | Matching before/after records, cutoff, selected prompt and equivalent support | E7 useful evidence removed, E8 irrelevant evidence prioritized |
| Generation | Original request/history, actual allowed prompt and original answer | E9 answerability/abstention, E10 unsupported content, E11 model knowledge, E12 required omission, E13 misreading, E14 intent alignment, E15 time, E16 numbers |
| Chunking | Source documents and indexed chunk boundaries | E1–E3; selected passages alone are insufficient |

The ledger uses stage statuses `supported`, `ruled_out` and `unresolved`.
MESEC makes final E predictions using its own rubric. B2's question category and
verifier status are not final E assignments. Missing traces may leave a stage
unresolved even when a factual follow-up succeeds.

## Stopping, retries and checkpoints

- Stop for no useful distinct factual target, trace-only remaining checks, or budget.
- Draft rejection, format recovery and API errors are recorded separately from answers.
- Save the pending question before answering and verify saved replies before continuing.
- A completed compatible checkpoint is reused. Prompt, model, input or budget changes
  may require a new output folder. The runner checks compatibility before model calls.
- Zero-probe, partial and interrupted interviews must be distinguished from completed
  diagnostic evidence when interpreting B0/B2 differences.

## Research provenance

The primary documented inspiration is adaptive follow-up with response feedback in
[LLM-as-an-Interviewer, Kim et al. (2025)](https://aclanthology.org/2025.findings-acl.1357/).
B2 adapts that interaction idea to original RAG evidence and failure attribution.

[Sufficient Context](https://arxiv.org/abs/2411.06037) motivates checking whether
context can answer a request. It does not establish the project's E-code rubric.

Earlier upstream comparison experiments cite
[Pairwise Ranking Prompting](https://aclanthology.org/2024.findings-naacl.97/) for
passage comparisons. That technique is not the saved-context V3 interview loop.

The repository places the static Xie implementation in
`failure_classification/questiongeneration/xie_method.py`. Treat B1 as a comparison
protocol and document matched evidence access, model and budget. No direct QACheck
code provenance has been established by this cleanup. Source grounding, exact
anchors, the original-trace ledger, overlap rules and stopping heuristics are
project implementation decisions whose attribution utility requires measurement.

## Files used by the saved-context pilot

| File | Responsibility |
| --- | --- |
| `run_pilot.ps1` | Fresh run orchestration, completion gate and MESEC classification. |
| `saved_context.py` | CLI, saved-passage answerer, answer recovery, exports and model usage. |
| `dynamic_followup_q.py` | Draft validation, adaptive loop, review, checkpoint compatibility and model runner. |
| `interview_prompts.py` | Shared planning/review prompt text for V1–V3. |
| `diagnostic_verification.py` | Follow-up verification prompt, input pack and citation validation. |
| `inputs.py` | Original turn parsing and evidence allowlist. |
| `pilot_turns.py` | Frozen pilot selection, original traces and evaluator exports. |
| `trace_ledger.py` | Validated three-stage evidence ledger after an interview. |
| `classify_saved_context.py` | MESEC B0/B2 or explicit legacy classification, caches and refresh. |
| `mesec_adapter.py` | Native MESEC input and B2 supplement hooks. |
| `evaluate_saved_context.py` | Gold majority agreement, per-label metrics and B0/B2 differences. |
| `interview_server.py`, `interview.css` | Local multi-run interview viewer on port 8772. |
| `interview_reviews.json` | Saved manual question reviews keyed to exact interview evidence. |
| `json_io.py` | Shared atomic checkpoint replacement and Path serialization. |
| `api_client.py`, `model_defaults.py`, `model_response.py` | Credentials/routing, model settings and response-envelope validation. |

## Other supported modes and shared modules

| File | Responsibility |
| --- | --- |
| `__init__.py`, `__main__.py` | Package metadata and general dynamic CLI entry. |
| `evidence_guided.py` | CLI and execution for earlier evidence-scoped diagnostic modes. |
| `evidence_only.py`, `requirement_probes.py` | Evidence-only requirement investigation and public entry. |
| `evidence_inputs.py`, `evidence_prompts.py` | Scoped reference/evidence packs and prompts for those modes. |
| `evidence_routing.py` | Route questions using scoped evidence assessments. |
| `dynamic_investigation.py` | Hypothesis-oriented adaptive evidence comparisons. |
| `observed_attribution.py`, `observed_evidence.py` | Gold-blind original-run attribution contracts and allowlisted evidence. |
| `stage_adaptive.py` | Stage-specific adaptive interview protocol. |
| `stage_evidence.py` | Original/reconstructed/experimental stage provenance. |
| `type_coverage.py`, `type_checks.py`, `type_review_contract.py` | Coverage per E type, stage evidence and review contracts. |
| `upstream_evidence.py` | Requirement coverage and blinded passage comparisons. |
| `dragonball_rag_adapter.py` | External live single-query RAG adapter. |
| `preview.py`, `preview_viewer.py` | Reviewed first-question previews and their viewer. |
| `build_viewer.py`, `viewer_attribution.py` | Static reports and saved attribution explanations. |
| `stage_summary.py`, `stage_viewer.py` | Stage summaries and provenance displays. |
| `build_result_index.py`, `run_picker.py` | Local report index and run navigation. |
| `evaluate_attribution.py` | Offline scoring for other attribution exports. |
| `recover_cached_run.py` | Replay saved provider responses to recover checkpoints. |
| `resume_compatibility.py` | Narrowly versioned recovery compatibility for the earlier V6 mode. |

These modules retain callers, tests or public entry points. Removing a supported
experimental mode requires an explicit decision about retiring that protocol.

## Evidence review update

The `b2_followup_v3_evidence_review_v2` development condition supplies previous
diagnostic plans to both planner and reviewer. An empty V3 draft after a completed
probe triggers a stopping review, whose reason is saved in `review_decisions`.
Rejected stopping proposals return their concrete remaining target to the planner.
The ledger distinguishes retention of available candidate evidence from complete
answerability, and the classifier supplement includes balanced instructions to
cross-check original claims and counterevidence under the native MESEC rubric.
Adapter policy v2 separates cached B2 results from the preceding condition.

`run_pilot.ps1 -BaselineDir <run-folder>` verifies saved B0 input/model/settings
hashes before reuse and writes an offline evaluation after successful classification.
This comparison evaluates the revised B2 pipeline as a whole. Isolating adaptive
question selection requires a static condition with the same downstream processing.

## Refactor details

Nine prompt constants moved from the interview engine into `interview_prompts.py`.
Their string values were checked for exact equality before and after extraction.
The checkpoint writer moved into `json_io.py`; callers import it directly.
Existing engine-level imports remain available for existing callers. The old
inline writer and prompt definitions were removed from the engine.
