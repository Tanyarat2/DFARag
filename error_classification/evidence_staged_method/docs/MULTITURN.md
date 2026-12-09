# Opt-in MTRAG target-turn classification

This path classifies the designated target in each prepared `dataset/Failure_data`
record. It does not select failures, score answers, generate conversations or
diagnostic questions, or execute retrieval. Existing single-turn entry points,
configuration defaults, label definitions, validators and attribution rules remain
unchanged.

MTRAG reports all independently supported failures and does **not** select a main
failure. Existing single-turn attribution rules remain unchanged. The MTRAG path
skips both sole-label main assignment and the final primary-comparison request.

## Offline preparation

The 2026-11-25 reliability revision uses selectable recorded history spans for
context evidence, MTRAG-only E12 admission checks, and bounded targeted source-map
repair. Existing single-turn prompts and validators are unchanged.

The multi-turn CLI defaults to `--history-policy recorded-exposure`. Complete
preceding user questions AND assistant answers in dataset `history` remain
available for interpreting the target. `generation_history` contains only
messages whose exposure is verified by original execution evidence. Without
proof, exposure remains unknown. The former `dataset-full-conversation` exposure
mode is rejected: a full retrospective chat log cannot establish generator input.
For the ten prepared Vector targets, use the existing verified sidecar with
`--history-evidence`; it establishes exposed user questions and unexposed assistant
answers. Other methods need their own evidence; no Vector behavior is assumed.
Availability does not verify factual truth. Original questions, answers,
retrieved documents and selected passages remain unchanged.

The recorded `generation_trace.turn.rewritten_query` is passed to context
resolution and classification stages as `rewritten_question_hint`. Top-level
`rewritten_question`/`rewritten_query` are supported fallbacks. The hint aids
interpretation; the original question and explicit user corrections take
precedence. Unsupported rewrite additions remain unresolved. A rewrite is never
factual grounding or a replacement execution input.

From the project root:

```bash
python -m error_classification.evidence_staged_method.run_multiturn \
  --input dataset/Failure_data \
  --output result/mtrag_multiturn_preparation \
  --limit 10
```

The default performs **no inference** and does not construct an API client. It
writes classifier inputs, deterministic membership/threshold checks and a source
hash manifest. Use a fresh output directory. A single method JSON file is also
accepted. `--case-ids` selects already designated record IDs; `--all-cases` prepares
all supplied targets without selecting one per conversation.

Model execution requires the separate explicit `--execute` flag. Do not add that
flag until a pilot is authorized. The execution path uses the existing API client,
environment credentials, bounded passes and request caches. Experimental checkers
are not enabled by this runner. No default YAML changes are required.

Paid OpenRouter execution also requires `--spend-budget-usd AMOUNT`. The new
read-only `/auth/key` preflight requires the remaining key allowance to cover
that declared pilot budget. No allowance requests or model clients are created
during offline preparation. A shared guard totals reported costs across cases
and stops before another fresh request once the budget is reached or actual cost
is unknown. Cache hits remain usable without new charges. This is a guard between
logical requests, not a hard provider cap: an in-flight response or SDK transport
retry can overshoot. The preflight verifies the key limit, not account credits or
concurrent workloads; other providers do not expose this OpenRouter allowance
check. Account limits and credentials are never changed automatically.

Old paid launch commands need an explicit budget, and old source snapshots must
be refreshed before running changed code. Historical results and configurations
must remain intact; prepare a new output directory and caches.

### Reliability checks and limits

Fresh context-resolution requests use `history_ref` selectors (`h0`, `h1`, ...)
instead of recopying quotations. Python restores original message indices and
exact text; conflicting or unknown selectors remain validation errors. User
constraints may select only user messages. The prompt explicitly preserves
unrevoked settings across follow-ups, and a self-contained latest question can
remain verbatim with no history evidence. Fresh ambiguous replies must explain
distinct competing interpretations and a material difference. Missing optional
specificity alone does not establish ambiguity. No parser rule automatically
promotes an ambiguous interpretation to resolved. The same bounded repair limit
applies; improved live interpretation still requires an independent pilot.

The default MTRAG E12 path now requires a validated correctly answered requested
part (with mapped fact IDs) as well as a different essential omission. Omissions
declare `essentiality`, `essential_reason`, `request_quote`, and
`request_message_index` (null for the current question). Optional/uncertain
reference details and unanchored nominations do not establish E12. Exact request
anchors do not prove semantic essentiality; that judgment still needs review.
This is additional MTRAG admission, not a changed definition or single-turn rule.

Source mapping freezes independently valid claims before its one correction.
Only missing/rejected assertions are requested; numeric/negative coverage gaps
include exact original answer context and token selectors. A correction cannot
resubmit a valid frozen claim. Invalid spans cannot hide an uncovered number,
and an empty map cannot silently cover a numeric or negative assertion. Pure
clarification requests are excluded from factual mapping and generation checks;
factual assertions alongside them remain checked. Failed repairs retain valid claims and
explicit unresolved gaps. The recorded age-18 failure is replayed offline.

`stage_validation_errors.conversation_resolution` and `final_detection` expose
context errors even when generation formatting passes. Reporting separates
generation format, context status, technical validation, and unavailable stages.
Missing parent documents remain an evidence limitation rather than a format
failure. Technical success never asserts semantic classification accuracy.

Blinded review packets can be prepared with
`python -B -m error_classification.evidence_staged_method.review.prepare_multiturn_review`.
They contain original target evidence, exposure metadata, unchanged definitions
and blank annotation forms. Previous machine labels, judge scores and rationales
are excluded. The unblinding key is separate. No independent annotations are
created merely by exporting these packets.

## Input contract

| Prepared field | Classifier representation |
|---|---|
| `case_id`, `turn`, `dataset_turn`, `id`, `method`, `run`, `task_id` | Target identity; `turn` is one-based |
| `question` | Unchanged `original_question` |
| `answer` | Unchanged evaluated `original_rag_answer` |
| `gold` | `gold_answer`, retaining the existing E9 policy |
| `history` | Ordered preceding user/assistant `conversation_history` |
| `retrieved_documents` | Twenty same-execution `retrieved_candidates` |
| `selected_passages` | Five ordered same-execution `generation_context` passages |
| `gold_documents` | Evaluator reference passages in `source_documents` |

`retrieved_documents`, `selected_passages` and `answer` belong to the same original
MTRAG execution under this dataset contract. The null `original_*` placeholders
are ignored. Judge results, annotation labels and experiment metadata are not
copied into prompts. `contexts`, when present, must agree exactly with selected
passage text/order. Future messages or an inconsistent `conversation` are rejected.

Passages retain their original IDs and text. Citation `chunk_id` is the recorded
ID. Document membership uses an explicit `doc_id`/`document_id`, otherwise the
exact recorded ID as an atomic document identity. Explicit parent membership can
be propagated across an identical retrieved/selected ID. Parent IDs are never
inferred from offsets, Dragonball ID syntax, rank or text similarity. Summary
`source_passage_ids` are retained but do not automatically establish membership
or entailment. Conflicting IDs/text or selection outside a complete candidate set
are rejected. Duplicate same-ID records remain in order and count as one document.

## History and shared interpretation

Use the API explicitly:

```python
from error_classification.evidence_staged_method.data.multiturn import build_mtrag_case_input
from error_classification.evidence_staged_method import StagedFailureClassifier

case = build_mtrag_case_input(prepared_record)
prediction, audit = StagedFailureClassifier(runner, multiturn=True).classify(case)
```

The resolver sees only the current question and preceding dialogue, excluding the
target answer, gold and judge results. It returns a classification-only information
need, exact history references, grounded user constraints/corrections and uncertainty.
It handles pronouns, elliptical questions, comparisons, topic shifts and temporal/
numerical dependencies. Resolution is a model judgment, not verified semantic truth.

The same resolution and dialogue are supplied to relevant assessments: essential-fact
mapping, usable fact tracing/retrieval assessment, answer-source mapping and generation
judgment. The original question and saved RAG inputs
are never replaced. E9 now uses the shared metadata-first policy and a question-scoped response assessment; see E9_POLICY.md.

Full previous dialogue remains available for retrospective reference resolution.
Only messages with verified exposure enter `generation_history`, including exposed
assistant statements as origin evidence. User premises require explicit claim-level
`use: task_premise` annotations; they are not independently verified world facts.
Questions and conjectures must not be mistaken for factual assertions. Historical
world facts need independent support. Missing history or unknown exposure remains
explicit and cannot establish complete generator input.

An unfamiliar literal term or acronym is listed in `unresolved_terms`; its unknown
expansion alone does not make an otherwise explicit request ambiguous. Ambiguous
or incomplete resolution holds scope-dependent checks at unknown and skips fact
tracing and E5/E6 requests that would require an assumed interpretation. E12/E14
remain unknown in that situation. Intrinsic factual claims with explicit bindings
can still be assessed against the actual generator input. Earlier assistant claims
are not thereby verified. Unknown is a valid outcome, not a formatting failure.
E9 and deterministic E7/E8 diagnostics retain their separate existing policies.

## Preserved evidence policies and limits

- E4 still needs essential indexed support and complete initial-retrieval absence
  evidence. Equivalent/complementary support counts; gold IDs alone do not decide
  E4. Retrieved passages provide an observed index subset. Optional explicit
  `indexed_reference_chunks` may supply additional actual indexed evidence; gold
  passages are never silently promoted to index records. A missing required fact
  can remain unknown if indexed availability is not established.
- E7 still uses at least 50% loss of distinct retrieved gold documents. E8 still
  requires two distinct retrieved gold documents in the top three of five selected
  entries. These computed stage findings are retained with their own origins;
  MTRAG does not require a causal-primary decision before reporting them.
- E9 uses verified original current-task answerability metadata first. Missing metadata can use the exact legacy sentinel; arbitrary mtRAG prose is not assumed answerable. Metadata never rewrites gold or adds an independent ambiguity trigger.
- E10–E16 retain source, answer-span, omission, misuse, chronology, number and
  overlap requirements. An unresolved finding is not evidence of a correct answer.
- The prepared gold records are reference passages, not full parent documents.
  They cannot alone establish E1–E3 document-preparation defects. Distinct passage
  IDs are not automatically grouped into an inferred parent document. The MTRAG
  runner skips these unavailable checks instead of paying for a chunking request.

`policy_diagnostics` explicitly reports whether E8's unchanged two-document
threshold is feasible given the recorded/retrieved gold documents. It also reports effective dataset answerability, source verification and unresolved conflicts. `recorded_answerability` is now consumed by the deterministic E9 assessor only with verified current-task provenance. It is excluded from the E9 behavior prompt; unanswerability does not itself emit a failure label.

## Bounded generation and recovery

The MTRAG default separates generation into claim batches of **up to four** and one coverage
request. Every batch retains the entire evaluated answer, all actual selected
passages and preceding dialogue. Short, reversible passage selectors, compact JSON,
shared inspection scopes and reused schema enums reduce repeated text. Selectors
are expanded to original passage IDs before validation; no identity is inferred
from their numbering or from text similarity. The allowed reference-subject scope
catalog is explicit, and an empty scope permits only an empty selector list.

Before a claim is frozen, it passes **both** existing validators:
`apply_claim_judgments` and `findings_from_claims`. This catches the observed pilot
failure where an unsupported judgment also claimed supplied-fact misuse. A valid
unknown judgment is complete and is not retried. Coverage is assessed separately
with only fully validated frozen claim judgments;
an explicit `answer` reference expands to the unchanged recorded answer before
the existing validators run. It is a citation of the response under examination,
including for omitted/unknown aspects; it does not assert that the aspect was
answered or that the response is true.

Only rejected/missing claim IDs enter the bounded repair pass. The repair prompt
contains their specific errors and complete evidence, without repeating the entire
previous failed reply. A length-capped large batch is repaired in groups of two;
each claim still receives at most one correction. Valid claims survive unrelated
failure. A failed coverage correction retains an earlier usable partial coverage
reply rather than erasing it. Unknown or failed claims remain explicit; no model
decision is coerced to make an existing validator pass.

`--claim-batch-size` accepts 1–8 (default 4); 2 retains the smaller batch profile,
and 0 restores the monolithic comparison path.
Default output budgets are 6000 tokens per claim batch and 4000 for coverage,
configurable with `--generation-max-output-tokens` and
`--coverage-max-output-tokens`. These are request caps, which a provider may share
between reasoning and visible output. `--generation-reasoning-effort low` is an
explicit optional API setting; omission preserves the provider default. Endpoint,
model and credentials are never changed automatically. Unsupported settings or
credential/configuration HTTP errors stop the pilot and are recorded.

Use `--reuse-cache-from PATH` with a **new** output directory to recover from a
previous run. Recovery first verifies unchanged target identity, raw question,
answer, gold, history and execution evidence. HTTP response caches require exact
request hashes and current validation. New generation prompt/schema versions do
not reuse old generation replies. Unchanged upstream requests can still reuse
compatible responses; a prior failed response/correction chain may need new calls.
Historical inputs, results and caches are read only. This does not replay old labels
as current classifications.

Separate per-claim checkpoints store only judgments that passed both validators.
They bind the current claim prompt/schema, full case/fact/trace/source inputs,
model/connection, policy version and generation output settings. They are revalidated
on every read. Regrouping unchanged claims can reuse these judgments; changing the
evidence or prompt contract invalidates them. A malformed or partially failed batch
therefore need not cause valid claims to be generated again during recovery.
`generation_recovered_claim_ids` and `generation_claim_checkpoint_hits` report these
recoveries separately from exact-response `cache_hits` and newly billed `api_calls`.

Every returned request has a per-case `request_checkpoints/*.jsonl` entry, including
invalid replies, usage, served model, finish reason and provider cost when reported.
Validated replies are cached immediately. Case usage is saved even on failure;
cache hits are explicitly distinguished from new billable responses. Credentials
are excluded. A restored run may still need paid requests for changed or failed
stages; recovery is not a zero-cost rerun guarantee.

`unresolved_generation_claim_ids` includes missing or rejected judgments and invalid
source-map claims. `generation_unresolved_claim_reasons` supplies reasons; valid
but semantically uncertain judgments have their own `generation_uncertain_claim_ids`.
Final `stage_validation_errors` remain authoritative. Coverage selection records
the retained attempt in `generation_coverage_selected_attempt`.

Result additions are opt-in: `conversation_resolution`, its audit/request count,
`target_identity`, `selection_membership`, and `multiturn_held_checks`. A contextual
target normally adds one resolution request, with at most one format/evidence
correction. Total request accounting includes this phase.

`failures` exports the full `all_supported_failures` set in taxonomy order, with
`supported_failures` retaining semantic label assessments and `pipeline_failures`
retaining computed findings. There is no ranking or single-label export cap for
MTRAG. `final_detection` reports findings and unresolved checks; compatibility
primary fields are null/not requested and `primary_selection_requests` is zero.
For resolved targets the default normally uses fact mapping, fact tracing,
retrieval assessment, answer-source mapping, `ceil(valid_claims / batch_size)`
claim judgments and one coverage request, plus context resolution when history
exists. Conditional E9 and bounded corrections can add requests. A truncated large
batch can have two disjoint repair requests during its one repair pass.
Batching can increase request/input-token counts; actual cost savings and improved
semantic reliability require a separately authorized small pilot.

An offline paired plan on the same 86 source claims from the ten-record paid pilot
uses 34 first-pass generation requests with this profile versus 55 with the prior
two-claim profile. Prompt-plus-schema text is about 59% smaller. These figures
exclude corrections/upstream stages and use planning stubs, not new classifications.
They are not measured API savings or evidence of improved classification accuracy.
No JEV model, endpoint, credential, reasoning default, E1–E16 definition, evidence
validator, E7/E8 threshold, or E9 policy is changed by this update.

Saved pilots can be projected with `reporting.multiturn.detection_view` without
rerunning any model or altering their historical outputs, audits or billed usage.

## Offline tests

### Exposure-aware history

The historical strict mode remains available explicitly with
`--history-policy recorded-exposure --history-evidence PATH`. It accepts an
offline sidecar with `cases` keyed by exact
case ID. Entries may contain only `generator_history_evidence`, `history_grounding`
and separate `historical_evidence` documents. A sidecar cannot replace execution
questions, answers, current retrieved/selected passages or target identity.
In this strict mode, without a proof, **both user and assistant exposure are unknown**; retrospective
presence alone never supplies generator evidence. A history-free first turn has
an observed empty history.

Both the CLI and low-level adapter use verified exposure. Request and claim-cache
policies bind the history proof, mode and rewritten hint; old assumed-exposure
inputs cannot be mixed during recovery. Historical inputs with unchanged valid
exposure proofs remain readable; their stored results are never overwritten.

The proof binds target question/answer, history, document identities and current
execution evidence. Supported formats are a complete recorded chat request with
explicit ordered historical message bindings, or the independently audited Qwen
schema-2 user-only prompt reconstructed exactly and checked against its saved
`wire_messages_sha256`. The latter also checks the audited system-prompt hash;
the schema number or method name alone proves nothing. Exported proofs retain
source file hashes, line numbers, reconstructed messages and prompt provenance.
Other prompt formats/configurations need their own audit; leave exposure unknown
until one exists. Supplied execution artifacts and grounding reviews are trusted
inputs, not cryptographically authenticated assertions.

Each `history_evidence.messages` entry has an ID, role, original message index,
exposure (`exposed`, `not_exposed`, `unknown`), default unverified grounding and
exact-span `grounding_claims`. Only exposed entries enter `generation_history`.
Grounding annotations use `message_index`, exact `quote`, and
`status: supported|contradicted|unverified`. Supported/contradicted annotations
require `reviewed_by`, `reason`, and exact independent `evidence` citations into
current selected passages, indexed/reference evidence, or separately recorded
historical evidence. Dialogue and the target answer cannot verify themselves.
These links are validated for identity and exact occurrence; semantic entailment
of an independent source remains a reviewed judgment, not a string-match proof.
Unannotated spans stay unverified. Explicit user premises can use
`status: unverified, use: task_premise`; availability of a premise does not prove
its world truth. The classifier does not automatically mine factual annotations.
An assistant statement can also be a conditional task premise when the current
user explicitly authorizes it. This needs `use: task_premise`, a reviewed reason,
and `premise_authorization` citing the exact current `original_question`. Its
grounding stays unverified: calculating from an assumed value does not verify it.

Source mapping retains exposed historical origin even when grounding is
unverified or contradicted. Positive generator-support tracing and E12–E16
admission require usable quoted current evidence, independently supported history,
or an explicit exposed user premise. Unverified assistant origins cannot alone
establish those mechanisms or answerability. Repetition alone does not establish
new invention; incomplete exposure cannot establish no-source absence for E10.
Existing semantic, numerical, chronology and E11-origin prerequisites still apply.

`history_coverage` reports current retrieval separately from history availability
and effective generator support; it never changes E4's indexed-evidence policy.
History never changes the document sets counted by E7/E8. E9 uses verified dataset/reference status and scoped target-response behavior; legacy single-turn sentinel contracts remain supported.
Exposure/grounding audits bind MTRAG request hashes, claim checkpoints and recovery
checks; incompatible old inputs must be freshly prepared. Large prompt proofs
remain in audits, while generation prompts receive compact exposure/grounding
metadata instead of duplicate copies of reconstructed execution prompts.

Offline preparation of conversations uses actual `id` fields, in dataset order,
with all already-designated targets for each selected conversation reported:

```bash
python -B -m error_classification.evidence_staged_method.data.prepare_history_pilot \
  --input dataset/Failure_data/Vector.json \
  --output error_classification/evidence_staged_method/pilots/NEW_PREPARATION \
  --generation-root /path/to/original/vector/generation \
  --prompt-source /path/to/original/srcs/generators/prompts.py
```

The manifest reports multiple existing targets rather than inventing a first
failure rule. Conversations absent from `Failure_data` cannot be enumerated from
that file; no target is synthesized. `--case-ids-file` freezes the prepared case
list for later CLI execution; pair it with `--all-cases` so a record limit cannot
silently truncate an explicitly approved list. This does not execute the entire
dataset: the case-ID filter remains mandatory for this pilot.

```bash
python -B -m unittest \
  error_classification.evidence_staged_method.tests.test_history_evidence -v
```

The new tests also rerun the historical arithmetic/chronology integration scenario
with explicit verified user exposure and premise annotations. The original test
`test_cross_turn_numerical_and_chronological_findings_use_user_premises` supplies
neither; its E15/E16 expectations conflict with the new conservative contract.
It remains unchanged outside this directory and is reported as a legacy fixture
migration requirement rather than weakening exposure checks to satisfy it.

```bash
python -B -m unittest tests.test_multiturn_classification \
  tests.test_mtrag_reliability \
  tests.test_mtrag_cost_controls -v
```

These tests use fixed model replies and temporary output folders. They check the
278 prepared records structurally without invoking model classification. Semantic
accuracy of live history resolution still requires an independently reviewed pilot.
The cost-control tests include the exact recorded failing claim reply in
`tests/fixtures/mtrag_frozen_claim_failure.json` and verify
that it is rejected before freezing, without altering the model's judgment.

Pure clarification requests are excluded from MTRAG factual source mapping and
generation-claim checks. For example, asking for more context about an
18-year-old does not assert an age limit and needs no supporting document.
Exact excluded spans and offsets are reported as `excluded_clarifications`;
the original answer remains unchanged. Factual clauses in the same response
still undergo the existing evidence checks. Recognition uses conservative
explicit request forms; uncertain mixtures remain subject to checking.
Conditional follow-ups such as "If you provide more details about the error or
environment, I can offer further assistance" are excluded too. An attached
factual explanation or technical recommendation remains subject to checking.

A response consisting entirely of a recognized clarification request skips
source-mapping and generation calls, reports generation checks as unassessed
(`unknown`), and records `generation_skipped_reason=pure_clarification_request`.
This does not establish correctness. Existing E9 and upstream stage policies
remain unchanged. The MTRAG reliability version invalidates prior checkpoints;
fresh E11/E15/E16 proposals require an exact factual `answer_quote` anchor.

The audit-fix revision distinguishes `world_fact`, `evidence_availability`,
`generic_advice` and `clarification_request` claims. Clear missing-information
acknowledgements and documentation advice are not converted to E10 solely from
`not_found` plus `not_established`. Uncertain non-factual exemptions remain
unresolved. Concrete factual assertions within advice or alongside disclaimers
must be mapped separately. False absence claims still require an exact supplied
counterexample and demonstrated misuse before a generation label is accepted.

Availability review keeps original retrieval, selected generator passages,
verified history, indexed evidence and references separate. Additional evaluator
records are shown only for availability review and cannot be selected as generator
sources. Existing stage-trace states are reported per requirement, without claiming
that they independently prove an entire absence statement. E4 still requires
essential indexed support missing from complete retrieval. E7/E8 keep their
document thresholds; no E10-to-upstream label conversion is performed. E9 is unchanged.
Essential fact mapping and E12 requirements are untouched by this revision.

MTRAG label aggregation now copies a finding's evidence before combining it with other
findings. Claim-level records retain their own evidence; the label-level check
contains the complete combined evidence. Label eligibility and historical
single-turn exports are unchanged.

The single-turn and multi-turn CLIs share optional prompt-size controls:
`--max-prompt-tokens`, `--context-window-tokens`, and
`--prompt-safety-margin-tokens` (default 1024). The estimate includes complete
messages, response schema, and the actual stage output reservation. Generation
uses its configured 6000-token cap and coverage its 4000-token cap by default;
these remain output limits, not input limits. No routed model capacity is assumed.

The offline estimator counts UTF-8 bytes conservatively, not exact model tokens.
It may reject a request that would fit with a specific tokenizer. Without explicit
limits, measurement is logged but no local size limit is enforced. With limits,
an oversized request stops locally before model dispatch; evidence is never
removed and the response budget is never silently reduced. A local size stop
does not incur or create an unknown model charge. It stops the multi-turn run,
writes execution errors and `prompt_size_checks/`, and leaves caches/results from
earlier completed stages intact. A stop before the first dispatch records
`inference_performed=false`. Ordinary request caches keep their exact-prompt
identities because sizing settings do not change any model input.

## Textual context and current-turn evidence

`conversation_context` is an additional, deterministic packet. It separates:

- `previous_turns`: recorded prior questions and answers, optional prior reference
  answers and their provenance, and per-stage exposure. Prior documents and
  diagnostic follow-up traces are not loaded into this packet.
- `reference_history`: optional evaluator-only preceding reference answers.
  Current `gold_answers` variants are never reinterpreted as historical answers.
- `actual_rag_input`: only verified exposed history for retrieval and generation,
  with separate completeness indicators. A stored message or rewrite hint does
  not establish exposure. Unknown execution history remains `unknown`.
- `history_mode`: `question_only`, `reference_qa`, `generated_qa`, `mixed`, or
  `unknown`. A verified reference-answer origin needs an explicit aligned
  reference and `history_answer_origins`; text equality alone is insufficient.

Optional reference history is supplied in a target record or the existing
`--history-evidence` sidecar, alongside existing exposure fields:

```json
{"reference_history":[{"turn_id":1,"question":"Who replaced Erich Honecker?",
  "gold_answer":"Egon Krenz.","provenance":"authorized reference source"}]}
```

Each reference must match a recorded preceding user turn and have provenance.
Only its text is projected; extra document fields are ignored. Reference history
is not fetched from other targets, held-out annotations or previous document
collections. If unavailable, the packet reports `partial_or_missing`.
`retrieval_history_evidence`, when explicitly available, uses the same exact
target/message binding with `kind=recorded_chat_messages` and an explicit
`stage=retrieval`. A generation reconstruction does not establish a retrieval
proof.

The existing context resolver accepts exact `history_ref` selectors and, when
references exist, typed `reference_ref` selectors. It still makes no additional
calls beyond the existing resolution stage. Reference answers help establish
intended meaning; the resulting `cross_turn_diagnostics` separately reports what
was inferable from each actual stage input, missing or unknown context, referenced
turns and possible historical origins. These fields never create an E-code.
An expanded interpretation is not generator evidence. Missing input alone does
not establish an intrinsic retrieval/generation failure.

Error propagation is never automatically `supported`. Exposed, source-mapped
historical text also repeated in the current answer, with a differing reference,
can establish only `possible`: textual difference does not establish factual
error, and repetition does not establish causation. Unexposed answers cannot
propagate through history. Correctness of previous turns is not reclassified.

Fresh MTRAG transport prompts can reuse repeated exact document bodies through
an explicit text table. Every original catalog selector, document ID, source,
rank and provenance field remains present; only repeated `quote`/`text` bodies
are referenced. Sharing text does not merge document identity or stage membership.
No summaries, historical document expansion, top-k reduction or additional model
calls are introduced. The original case and validator inputs remain unchanged.
`document_prompt_checks/` logs before/after byte sizes and exact duplicate-body
savings; ordinary `prompt_size_checks/` measures the actual packed request plus
schema/output reservation. The original prompt is retained when packing would
not reduce its byte size.

New context data/prompt versions enter request and claim checkpoint identities.
Recovery refuses changed context packets; historical prepared inputs without the
optional packet remain loadable and valid. Use fresh output/cache directories
for comparisons. Single-turn prompts, validators, taxonomy, C11 defaults, main
failure policy and output budgets are unchanged. The maintained multi-turn CLI
continues to support staged B0 only; this change does not enable B1/B2 experiments
or modify their gold-blind question generation inputs or diagnostic limits.

Changing actual RAG execution to reference-Q/A or generated-Q/A history is a
separate experiment. It requires new generations and, when rewriting/query or
selection changes, new upstream execution traces. Keep original question-only
results and all new history modes in separately identified runs.

## Recovering original prior reference answers offline

The optional `--reference-tasks FILE [FILE ...]` flag reads explicitly supplied
official mtRAG generation-task exports, such as `reference.jsonl` and `RAG.jsonl`.
It is disabled by default and does not change RAG history mode or execution.
The original data is installed locally under:

```text
dataset/mtrag_reference/generation_tasks/
```

The saved RAG loader retained only user questions; its saved target contains the
current reference answer. That projection omitted the prior references even
though the original task exports retain them. Raw `conversations.json` also has
overlapping conversation versions without the task IDs used in saved results;
question-text matching alone is not a safe join.

Recovery joins the exact saved conversation ID and canonical `<::>` task/turn
identity, verifies dataset/collection identifiers and the **complete user-question
prefix**, and checks each prior answer against both the target's reference
dialogue and that earlier turn's own reference target. Only outer whitespace is
normalized, matching the upstream question loader. The documented `cloud` /
`mt-rag-ibmcloud-...` and `fiaq` / `fiqa` identifiers have explicit mappings.
Multiple supplied exports must independently agree; duplicated anchors or prior
tasks remain ambiguous even if their text is identical. Missing or conflicting
joins leave the affected references absent and record an unresolved reason.
When the saved current gold answer is available, it must also match a source
target variant, providing an extra check on the reference version. It is used
only to validate the join and never copied into previous-turn history.
Conflicts with explicitly supplied reference history raise an error instead of
silently replacing it.

The reader projects only identity, speaker/text and reference-target text for
matching. Document/context values are skipped without decoding or retaining
their JSON values. Unrequested future tasks are not indexed, and the current
target's answer is not recovered into preceding history. Original files, answers,
retrieval traces and exposure proofs are never rewritten.

New prepared cases contain evaluator-only `reference_history` inside the existing
`conversation_context`, plus a separate `reference_history_recovery` audit. The
audit records file SHA-256, exact line, conversation/task/turn, dataset/collection,
and the target anchor used for each join. The CLI also writes
`reference_history_recovery.json`. Reference provenance travels with each answer;
it does not establish exposure, independent factual grounding, or generator input.
Recovered references never enter `conversation_history`, `generation_history`,
retrieved/selected collections, or gold-blind question-generation inputs.

For offline preparation, add these arguments to the existing 10-target command:

```bash
--reference-tasks \
  dataset/mtrag_reference/generation_tasks/reference.jsonl \
  dataset/mtrag_reference/generation_tasks/RAG.jsonl
```

Use a fresh output directory and retain the existing `--history-evidence` proof
when available. Omitting `--execute` performs no inference. Enriched reference
context changes request/checkpoint identity; caches from unenriched cases cannot
be mixed into the new inputs. Reference text and its provenance add prompt tokens,
so cost/size comparisons must use the enriched evidence policy on both sides.
