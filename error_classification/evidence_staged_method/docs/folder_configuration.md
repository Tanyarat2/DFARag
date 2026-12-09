# configuration

Load and validate YAML/CLI settings.

- `config.py`: YAML defaults, validation and CLI overrides.

The standard and official configurations use
`dataset/singleturn/annotations_with_passages_final_answer_nonambiguous.jsonl`
for evaluation: 231 questions, excluding IDs 2276, 2278, 2279 and 2280 using the
original Dragonball `metadata.ambiguous` flags. The original 235-question dataset
and historical results are preserved. The adjacent `.manifest.json` records the
exclusion rule, IDs and file hashes. Custom `--input` overrides and historical
frozen experiments must apply the same scope explicitly when comparing scores.

The isolated answer-first E10/E13 experiment is disabled by default. Enable it
with `simple_e10_e13: true` or `--simple-e10-e13` on the staged engine. It does not
require Phase 1.5 or `generation_phase2`. It adds answer-only assertion extraction
and a whole-context support/mechanism assessment, then replaces only E10/E13
checks. The stable stages still produce E11/E12/E14–E16. Main-selection policy is
unchanged. Do not combine it with the custom `verify_claims` experiment.

Official RAGChecker remains optional. With `official_ragchecker` enabled, the new
path consumes the official response/context diagnostics already computed by the
existing integration. Programmatic callers may instead pass a saved
`official_ragchecker_record` to `StagedFailureClassifier(...,
simple_e10_e13=True)`. Reuse requires matching model, question, response, context
membership/text/order and a completed record. Gold-answer agreement diagnostics
are excluded from the focused decision payload. No routine RL_F check is added.

Trace fields: `simple_e10_e13.extraction`, `.decisions`, `.findings`,
`.official_diagnostics`, `.retry_decisions` and `.validation_errors` retain the
proposals, actual spans/passages, role disagreements, accepted links and reasons
for rejection. Claims are scoped to this mapping policy; a matching numeric ID
in the legacy map does not imply the same claim. `generation_evidence_records`
retains its source mapping and marks the experiment's claim namespace. Citation
validation checks records and prerequisites; it does not prove model entailment
judgments correct. Do not enable the experiment globally based on software tests.

The independent trace-normalization fix is also disabled by default:
`preserve_trace_evidence: false`. On `engine: staged`, explicitly enable it with
`--preserve-trace-evidence` or the corresponding YAML boolean. It changes only
normalization of existing legacy fact-trace replies. It does not enable Phase
1.5, Phase 2, `simple_e10_e13`, custom verification or official RAGChecker.

The same trace prompt, response schema and transport/retry contract run first;
the opt-in path then normalizes those saved raw replies. It preserves raw
uncertainty and all valid cited members instead of promoting a matching short
anchor to complete coverage. Existing structured Phase 1 AND/OR traces continue
through their unchanged normalizer. Phase 1.5 semantic verification is not mixed
into this path.

`fact_stage_trace.facts` retains the existing status/reason/evidence fields.
Legacy consumers receive `unknown` for a raw `partial`/`unresolved`; the raw
status and partial coverage remain available under
`fact_stage_trace.normalization_details[fact_id][stage]`. These details separate
quote validity, proposed support sets, established set IDs, rejected citations,
normalization issues and model-assessed sufficiency. The trace stage audit keeps
both its original raw output and `legacy_record`. Extra diagnostics remain
outside the trace facts supplied to existing model prompts.

No new evaluator or routine model call is added. Bounded consistency checks
withhold coverage for invalid citation groups, explicitly incomplete component
coverage, invalid declared arithmetic or a cross-currency comparison without a
recognized cited basis. They are not a general entailment oracle: semantic
verification remains false, and unusual valid currency-basis wording can still
be deferred. Unknown does not assert that the answer is unavailable or false.
Preserved richer evidence can increase downstream prompt length; changed
responses/retries and production token cost require a separate live evaluation.
