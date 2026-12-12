# B2 adaptive follow-up questions

See [ARCHITECTURE.md](ARCHITECTURE.md) for the current V3 pipeline, question rules,
research provenance, run command and complete file map.

## Completed native 16-case run: Gold / B0 / B2

The repository includes the 35 saved follow-up Q&A pairs and both B0/B2 results
for all 16 native cases. After pulling, start the viewer from the repository root:

```sh
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_live_pilot_6 --port 8773 --open-browser
```

On Windows, `START_NATIVE16_B0_B2.bat` selects an available port automatically.
The purple Gold badges read the existing human annotations; B0/B2 panels read
the saved `failure_classification` predictions. Viewing makes no model calls.
See [the run guide](../../result/question_generation/native16_live_pilot_6/README.md)
for provenance and the SelfRAG C01 annotation-variant note.

## Version 3 pilot (4-step pipeline + 3-stage trace evidence ledger)

V3 implements the domain-agnostic 4-step diagnostic pipeline:
1. Identify the user's request and track one concrete problem facet at a time (`issue_type` + exact original quote).
2. Ask a discriminative, open-ended first follow-up that splits `competing_hypotheses` without leaking expected answers or failure codes.
3. Verify each follow-up reply against supplied passages and separate follow-up-only behavior from the original answer.
4. Branch the next question dynamically from what remains unseparated, or stop early for original-log inspection when only retrieval/reranking trace checks remain.

After each case's interview, `trace_ledger.py` builds a gold-blind **3-stage trace evidence ledger** (`diagnostic_ledger.json`, also embedded in `classification_input.json` as `diagnostic_evidence_ledger`) linking every probe to the original answer and checking `Retrieval`, `Reranking`, and `Generation` (`supported`, `ruled_out`, or `unresolved`) while keeping any fresh follow-up retrieval strictly separate from original round-1 traces.

```powershell
$run = 'outputs/question_generation/b2_followup_pilot_v3_refined'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --interview-version v3 --max-questions 4 --output-dir $run --dry-run

$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenRouter API key' -AsSecureString)).Password
$env:OPENAI_BASE_URL = 'https://openrouter.ai/api/v1'
$model = 'openai/gpt-6-luna'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --interview-version v3 --max-questions 4 --output-dir $run --model $model --review-model $model --answer-model $model --reasoning-effort low

# Matched MESEC evaluation (uses friend's hash-locked MESEC engine via runtime wrapper):
python -B -m Question_generation.B2.classify_saved_context --output-dir $run --engine mesec --condition b0 --model $model
python -B -m Question_generation.B2.classify_saved_context --output-dir $run --engine mesec --condition b2 --model $model
python -B -m Question_generation.B2.evaluate_saved_context --output-dir $run
python -B -m Question_generation.B2.interview_server --output-dir $run --port 8773
```

## Version 2 pilot

V2 requires a diagnostic plan with an exact original target, the uncertainty left
by the latest reply, the new evidence sought, and the factual distinction the
answer could resolve. The reviewer checks that plan against previous replies.
Repeated requests for unavailable studies or extra precision should be rejected.

V2 writes a classifier input and deterministic E4/E7/E8 checks for every selected
case before interviewing and refreshes them after each case, including partial
runs. Reference passages go only to classifier exports. The interview receives
original query, answer, history and native traces.

```powershell
$run = 'outputs/question_generation/b2_followup_pilot_v2'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --interview-version v2 --output-dir $run --dry-run

$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenRouter API key' -AsSecureString)).Password
$env:OPENAI_BASE_URL = 'https://openrouter.ai/api/v1'
$model = 'openai/gpt-6-luna'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --interview-version v2 --output-dir $run --model $model --review-model $model --answer-model $model --reasoning-effort low
python -B -m Question_generation.B2.classify_saved_context --output-dir $run --model $model
python -B -m Question_generation.B2.interview_server --output-dir $run --port 8773
```

The shared classifier reviews all exported cases with method B2, up to two
passes, independently of interview stopping and answer correctness. Results and
audits are saved as each case's classification_result.json. Its request cache
and matching completed results are reused on reruns.

E4/E7/E8 use the shared classifier's document rules. Current pilot exports have
reference passage IDs without verified parent document IDs. Their document
threshold results remain unknown until that mapping is available. Reference
passages and full original reranking records are retained for review.

## Eight-turn development pilot on Failure_data

Run from the repository root in PowerShell. The first command group validates
all eight exact turn IDs and their native candidate, reranking and generator
records offline. The second runs up to three adaptive questions per turn.

```powershell
python -m pip install -r Question_generation/requirements.txt
python -B -m Question_generation.B2.saved_context --pilot Failure_data --output-dir outputs/question_generation/b2_followup_pilot_v1 --dry-run

$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenRouter API key' -AsSecureString)).Password
$env:OPENAI_BASE_URL = 'https://openrouter.ai/api/v1'
$model = 'openai/gpt-6-luna'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --output-dir outputs/question_generation/b2_followup_pilot_v1 --model $model --review-model $model --answer-model $model
```

The selection in `pilot_turns.py` covers the eleven E-codes with at least
two annotator votes in the current failure exports, plus a disputed screening
case. Annotation counts guided development selection only. The CLI reads the
selected records from Failure_data and excludes annotations, gold and earlier
judge results from model calls. Reserve separate conversations for held-out scoring.

| Method | Conversation / turn | Majority codes used for selection |
| --- | --- | --- |
| Vector | C20 / 2 | E12 |
| HippoRag | C12 / 2 | E4, E7, E8 |
| Vector | C39 / 4 | E7, E8 |
| Raptor | C11 / 1 | E4, E6, E10, E14 |
| Raptor | C31 / 5 | E4, E5, E10, E14 |
| Raptor | C21 / 4 | E9, E13, E14 |
| Vector | C60 / 8 | E4, E13, E14, E15 |
| Vector | C56 / 2 | not_a_failure |

The OpenRouter answer model receives the original generator passages and
conversation. The planner can inspect original retrieval and reranking after
an abstention, unsupported claim or unresolved issue. The answer model keeps
the same passages on every probe. This tests conversation over frozen context.
Original-backend retrieval on a new query would be a separate experiment.
`qa_results.json` contains the interviews. Each completed case also has
`classification_input.json` with the original trace and verified probe observations
for the shared classifier. Repeating the command resumes compatible checkpoints.

### Read the pilot interviews in a browser

From the repository root, start the local viewer and open
[the Europa interview](http://127.0.0.1:8772/?case=1). The case list covers
all eight selected turns. Reload a case to read its latest checkpoint.

```powershell
python -B -m Question_generation.B2.interview_server
```

Each follow-up shows its answer, the reviewer's factual target, the verifier's
claim-level findings and outstanding questions. Older runs show the previous
answer in full beside the reviewer's rationale. To capture the planner's own
reason and an exact excerpt from a specific earlier answer, use a separate run.
When a gap comes from the user request or passage, the planner records the
reason and leaves the excerpt empty.

```powershell
$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenRouter API key' -AsSecureString)).Password
$env:OPENAI_BASE_URL = 'https://openrouter.ai/api/v1'
$model = 'openai/gpt-6-luna'
$run = 'outputs/question_generation/b2_followup_linked'
python -B -m Question_generation.B2.saved_context --pilot Failure_data --record-question-source --output-dir $run --model $model --review-model $model --answer-model $model
python -B -m Question_generation.B2.interview_server --output-dir $run --port 8773
```

This folder owns the B2 implementation. It generates one factual diagnostic
question, reviews it, asks the RAG backend, records the answer and available
traces, and uses those observations to choose another question. The older live
backend and saved-context loops cap at three probes. The reference-assisted
`evidence_guided` loop defaults to three and accepts `--max-questions 1` through
`6`; all modes can stop earlier.

## Files to edit

| File | Purpose |
| --- | --- |
| `evidence_only.py` | Default no-gold requirement extraction, adaptive probes, independent E1-E16 attribution and CLI workflow |
| `observed_attribution.py` | Allowlisted observed inputs, stage scopes, per-field necessary conditions and citation contracts |
| `dynamic_investigation.py` | Blind competing-hypothesis review after each answer, discriminating follow-ups, E6 counterchecks and no-progress stopping |
| `upstream_evidence.py` | Requirement/source coverage, E4-E8 comparison routing, and passage checks with hidden stage membership in both orders |
| `model_response.py` | Validate API completion envelopes and distinguish retryable malformed replies from explicit provider errors |
| `resume_compatibility.py` | Audited compatibility for the V6 response-handling and unfinished-planning patch only |
| `requirement_probes.py` | Public entry point for the no-gold v3 engine |
| `dynamic_followup_q.py` | `PROMPT` for question generation, `REVIEWER_PROMPT` for acceptance/stopping, `MAX_QUESTIONS` for the budget, `run_dynamic_method()` for the loop, and `main()` for CLI settings |
| `diagnostic_verification.py` | Verification prompt and exact evidence-quote validation |
| `dragonball_rag_adapter.py` | Default backend implementation and model/runtime placement |
| `inputs.py` | Load original question, RAG answer, history, and saved selected context with provenance |
| `preview.py` | Generate/review the first question without calling a RAG backend |
| `model_defaults.py` | Default budget model and reasoning policy |
| `saved_context.py` | Adaptive question-and-answer pilot using frozen saved passages |
| `evidence_guided.py` | Reference-assisted adaptive record inspection, matched static comparison, checkpoints, and final E1–E16 attribution |
| `evidence_inputs.py` | Keep original evidence and evaluator references separate; exclude human labels and exclude later probes from original classification |
| `evidence_prompts.py` | Initial uncertainty assessment, next-question planning, independent question review, scoped answering, and answer verification |
| `stage_evidence.py` | Validate saved experiment pairs, expose separate upstream scopes, and compute provisional passage-ID observations |
| `stage_viewer.py` | Show stage observability and later experiment findings apart from original attribution |
| `evidence_routing.py` | Validate structured coverage/alignment findings and gate dynamic selection checks on verified retrieval |
| `type_checks.py` | E1–E16 coverage ledger and stage-specific reference-assisted evidence packs |
| `type_coverage.py` | All-types dynamic/static interviews and independent type-specific evidence attribution |
| `build_viewer.py` | Side-by-side original turn, generated questions, scope, verification, and classifier output |

## Evidence-only attribution: no gold in any role (default)

`evidence_guided` now defaults to `--coverage evidence-only`.
`--coverage requirement-probes` is an alias for the same
`requirement_probes_v6_upstream_matrix_no_gold` protocol. The earlier v1/v2 requirement pilots used
gold-aware final judges. This protocol excludes reference answers/documents,
benchmark answerability, reference-ID metrics, human decisions and previous judge
labels before preparing model inputs. The final field judge is also reference-free.
Changing excluded reference fields does not change observed inputs or model requests.

Run from the repository root with the API environment already configured:

```powershell
python -B -m Question_generation.B2.evidence_guided `
  --input Failure_data/Vector.jsonl `
  --output-dir result/question_generation/vector_c20_b2 `
  --conversation-id 2f484ad8f3baf91136f040855892c82e `
  --coverage evidence-only `
  --strategy dynamic `
  --max-questions 4 `
  --model openai/gpt-6-luna `
  --reasoning-effort low
```

Add `--dry-run` to validate preparation without API calls. Use a NEW output
directory; historical paid results are never relabelled or rewritten as no-gold.
To resume an interrupted run with unchanged settings, use the SAME output directory.
Native JSONL trace handling changes the evidence available to the interview. Start
a new run directory when moving from historical V6 results to this reader.
The historical V6 transport patch accepted its exact previous implementation fingerprint
only when inputs, prompts, models, scope and budget are unchanged. It saves the old
and replacement manifests in `resume_transport_patch.json`; unrelated changes still
require a new directory. Successful cached requests, completed probes and field
judgments are reused. A legacy response-envelope crash before the first accepted
question restores that unfinished stage/target, recording a checkpoint repair.
Successful HTTP responses with missing/empty choices or message text retry at most
twice (three attempts total). Provider authentication/quota/request errors and a
token limit reached without final text fail explicitly. Invalid envelopes are not
cached; usage/error counts include received malformed responses. This transport
repair does not improve or alter the attribution criteria.
`viewer.html` shows every field's conditions, observations and exact evidence.
`qa_results.json` and `cases/*/attribution.json` contain the structured results.
The default cap is nine questions. This example allows four (maximum sixteen).
The cap counts diagnostic probes, not requirement extraction, question reviews,
blind hypothesis reviews, upstream coverage/pair checks, per-field attribution
calls or bounded repair calls.

V6 adds a requirement-by-source matrix before question planning. Each upstream
execution gets one coverage call, shared across its retrieval and reranking stages.
Cells distinguish sufficient, partial, insufficient and unknown observed coverage;
passage witnesses distinguish direct support, partial support, counterevidence,
topic-only matches, intent mismatch and unrelated content. Full group inspection
is recorded once in the model response; exact passage-local citations are checked
before being expanded into the saved matrix. Missing groups remain unavailable.

The matrix proposes concrete E4-E8 questions, not positive labels. Indexed support
missing from candidates suggests a miss/equivalence comparison; useful candidates
lost after reranking suggest a necessity/substitution comparison. A passage known
to help any requirement does not trigger a drift/irrelevance question merely for
failing another requirement. E8 questions inspect all requirements. Where a useful
dropped passage and a selected passage can be compared, two independent passage
checks hide source membership and ranks and reverse the presentation order. Both,
neither and complementary support are allowed. Disagreement is explicitly saved
as `order_sensitive`, not resolved by choosing the preferred answer.

Task priority is a heuristic count of competing explanations, not calibrated
expected information gain. Existing unresolved interview comparisons retain priority
after base attempts; completed matrix tasks are not repeated. The independent final
judge still checks original scoped records and its necessary conditions. Matrices
and pairs are unverified leads, never new reference evidence, and cannot establish
the original answer's cause from a later experiment. Generation field contracts,
strict E10 and no-gold access remain unchanged. Static questions are all locked
before probe answers or pair results; both strategies use the same initial matrix.

Research adaptations: [Sufficient Context (ICLR 2025)](https://arxiv.org/abs/2411.06037)
motivates query/context sufficiency without a gold answer;
[Pairwise Ranking Prompting (NAACL Findings 2024)](https://aclanthology.org/2024.findings-naacl.97/)
motivates passage comparisons. These papers do not validate this E4-E8 diagnostic
implementation. Offline tests check routing, source isolation, equivalent support,
failure handling and output integrity, not attribution accuracy.

There is no new retriever call in V6: E4 requires recorded matching indexed evidence
and a complete original candidate list. Search suggestions remain `not_run`; a
missing index/log cannot be recovered by more questions. Coverage adds one model
call per available execution, and each selected pair adds two calls outside the
diagnostic question cap (plus bounded repair attempts). Inspect `usage_attempts.json`.
The viewer shows **Requirement coverage before and after reranking**, exact witnesses,
and both orders of each passage comparison. JSON exports preserve the same data.

Requirements come only from the question/history. Questions inspect available
observed records. V4 records the current conversational function and required
response action with exact current/history anchors. The planner/reviewer receive
named targets, code definitions and necessary conditions; a claim-grounding probe
must map to E10, while abstention questions map to E9. A challenge/correction
prioritizes turn alignment; other turns prioritize grounding. Both Generation
comparisons are attempted before optional stopping when the cap permits. This
does not preassign a positive failure label. Judges recheck inferred intent from
the original records rather than treating it as an authority.

Questions inspect available
observed records, with Generation attempted first so an upstream drafting problem
does not consume its entire interview. Static questions lock before any answers;
dynamic wording may use prior unverified probe observations. All E1-E16 fields
then receive independent record checks, even when no dedicated probe fit the
budget or an earlier probe answer was mistaken. Probes are leads, not authorities.
Missing-prerequisite fields receive explicit unknown conditions without an API call.

V5 adds a blind `hypothesis_review` after every answer. The reviewer maintains
competing explanations, tests the answer against original sources, and identifies
a concrete next comparison on available records. Dynamic planning must address
that comparison before optional stopping. Older unresolved stages get priority
over newly opened gaps, so one stage cannot consume every remaining question.
Static questions remain locked before answers; their later reviews never affect
question wording or routing, and they preregister a meaning countercheck when
the budget permits.

Retrieval starts with whole-pool relevance rather than assuming semantic drift.
Positive E6 now requires a separate answered `meaning_countercheck` and a validated
same-execution contrast. That check asks whether the suspected passage instead
answers another required aspect, supplies relevant counterevidence, gives partial
support, or only seems mismatched because of an invented user-scope constraint.
Keyword overlap plus a missing detail is insufficient. The final judge independently
checks the original evidence and the three E6 necessary conditions; a budget cap,
failed/stalled contrast or missing information cannot force a positive label.
All four alternative explanations have separate supported/ruled-out/unknown states.
A positive E6 requires all four ruled out for a named candidate, and its final
condition citations must concern that same counterchecked candidate and execution.

The loop stops when available comparisons are resolved, needed information cannot
be recovered from these records, a comparison repeats without progress, or the
question cap is reached. Unresolved uncertainty is preserved. Each probe saves its
blind investigation review, and `investigation_history`, `investigations` and
`interview_stop_reason` explain the sequence in JSON/HTML. Every answer adds a
review API call outside the question cap. No paid accuracy claim is established by
the offline loop/validation tests. Use a NEW v6 directory; older paid runs are unchanged.

Each positive label requires all mechanism-specific conditions and source-role
citations. Each negative requires complete scoped inspection and an established
countercondition. Exact citation IDs expand into original substrings; source text
is never rewritten to accept a judgment. Fields fail independently. Temporal or
numerical non-applicability requires whole-answer inspection. A support gap is
reported separately even when strict fabrication or parametric origin is unknown.
V4 uses separate witness contracts for disproved conditions: showing that an answer
contains a requested detail does not also require selected-input evidence for that
detail. Exact question/history citations may be shared context across conditions;
actual passage/answer witnesses remain condition-local. Positive source and
mechanism requirements are unchanged. Strict E10 and E9 are not relaxed to fit
development labels. Held-out evaluation is still needed; no semantic improvement
is established by these execution/validation repairs alone.

| Field | Required observed evidence |
| --- | --- |
| E1-E3 | Original indexed chunks, their matching source documents and validated boundary witnesses; not just chunk length |
| E4 | Needed evidence in the matching original index, complete original retrieved candidates, and no equivalent retrieved support |
| E5-E6 | Whole retrieved pool, exact requirements and history; relevance and meaning are separate checks |
| E7-E8 | Validated same-execution candidate/selected lists and actual reranker order/cutoff; evidence loss and irrelevant retention are independent |
| E9 | Observable material ambiguity or exhaustive matching-corpus absence, plus an unjustified answer; selected/top-k absence is insufficient |
| E10 | Observable answerability and an established invented detail; lack of selected support alone stays a scoped observation |
| E11 | Observable information-origin evidence; missing selected support does not establish model knowledge |
| E12-E14 | Original answer, exact requested aspect/history and selected evidence; omission, misinterpretation and misalignment stay distinct |
| E15-E16 | Material original temporal/numerical assertions and recorded source dates, values, units or calculations |

Original selected-input identity is checked against generation traces for
input-dependent E10-E13 findings. Missing boundary/index/origin records remain
unknown. Later saved experiments have their own scope and cannot establish the
original answer's cause. Search reformulations are suggestions with
`search_execution=not_run`; this mode does not execute fresh retrieval. No single
causal primary is forced from independent field findings. Structural checks and
offline tests do not demonstrate semantic attribution accuracy.

## Historical gold-blind interview with reference-aware evaluation

The explicit `targeted`, `all-types` and `stage-adaptive` coverage modes below
retain their earlier reference-aware evaluator protocols for reproducibility.
Use `--coverage targeted` explicitly for earlier targeted commands that omit a
coverage flag. They are not the no-gold protocol described above.

### Stage-adaptive E4-E16 interviews (recommended for the current pilot)

Current protocol: `stage_adaptive_v3`. The v2 pilot did not establish improved
annotation agreement. All three generation screens failed validation, and v2's
administrative fallback incorrectly closed available checks as unavailable.
V3 retains independently valid blind checks and leaves invalid available checks
as `needs_followup`, while genuinely missing-record checks remain unavailable.
It accepts `not_applicable` for E15/E16 with an answer citation. Repeated validation
failures stop at the question cap with an unresolved budget reason, not a claim
that no useful check remains. This is a control-flow repair, not demonstrated
semantic improvement. Saved v1/v2 paid outputs are never rewritten.

For a future run use a NEW directory such as
`result/question_generation/raptor_b2_stage_adaptive_v3_3`.
V2 introduced independent per-code citation validation:
one invalid review no longer discards every otherwise valid code in that batch.
After the bounded batch repair fails, valid items can be retained from the saved
raw replies, with source-attempt/error audit. Quotes and verdicts are never rewritten.
E15/E16 non-applicability requires an answer quote rather than artificial gold
citations; other checks retain their mechanism-specific source requirements.

The blind screen now records its basis and needs the code's relevant source roles
before declaring a comparison resolved. Questions request whole-pool relevance
profiles and requirement-by-requirement retention; one useful hit does not decide
E5, and losing an optional related fact does not automatically establish E7.
Matched later record pairs can receive provisional findings despite unverified
file lineage; original-answer causation remains unestablished.

The final judge can use `task_unanswerable` as an E9 basis when the task metadata
is UNANSWERABLE and a reference is recorded. It must still demonstrate an
unjustified original assertion about that exact unanswerable aspect. Metadata alone
does not establish E9, and a conditional or an acknowledged limitation may be valid.
This benchmark-relative basis does not claim global corpus unanswerability.

Use `--coverage stage-adaptive --max-questions 6` for shared evidence questions
instead of one question per error code. Each available stage gets a base question:

1. Retrieval E4-E6: map the original request's essential facts to candidate evidence,
   including gaps, weak relevance and wrong meaning/entity/turn.
2. Reranking E7-E8: trace those same facts through the matching retrieved/selected
   lists; inspect both useful evidence dropped and irrelevant evidence retained.
3. Generation E9-E16: compare requested facts and answer claims with selected input,
   covering support, omissions, interpretation, alignment, time and quantities.

The codes are independent mechanisms, not increasing depth/severity levels. A
positive E4 does not exclude E5/E6 or a reranking defect for another requested fact.
One question/answer may support several code reviews. The generator/reviewer must
form a coherent shared evidence comparison rather than repeat generic code names.

A separate **gold-blind sufficiency screen** records each code as `resolved`
(enough observed comparison for evaluation, not a positive failure),
`needs_followup` (a specific remaining comparison on available records), or
`unavailable` (missing evidence cannot be recovered by asking again). Dynamic
follow-ups target only unresolved comparisons. No gold-aware judge result controls
the wording, routing, stopping or screening. The judge is called after ALL stage
interviews have ended and evaluates every eligible code independently.

The default six-question cap reserves a base question for each available stage.
Remaining slots are shared across stages; unused early-stage slots pass to later
stages. If all three stages are available, at least three slots are required.
Evidence-clear cases can stop after three questions. Budget-limited or missing-log
checks remain uncertain; the cap never forces a negative verdict. Invalid model
outputs have bounded repair and audit files, and API interruptions preserve probes.

E4 needs the matching index and a complete candidate pool; missing gold document
IDs alone are insufficient. E11 needs observable knowledge-origin evidence and
currently stays unknown with these exports. E1-E3 are outside this mode's scope.
Original retrieval/reranking records are missing in the three RAPTOR pilot cases;
`--include-saved-experiment` permits provisional checks of the LATER paired logs,
which cannot establish the cause of the original answer. No fresh retrieval runs.

```powershell
python -B -m Question_generation.B2.evidence_guided `
  --input Failure_data/Raptor.json `
  --output-dir result/question_generation/raptor_b2_stage_adaptive_v3_3 `
  --conversations 3 `
  --coverage stage-adaptive `
  --include-saved-experiment `
  --max-questions 6 `
  --model openai/gpt-6-luna `
  --reasoning-effort low
```

Add `--dry-run` to prepare without API calls. Use a NEW output directory; old
paid pilots are preserved. For a matched static comparator use `--strategy static`
and another directory: all questions/reviews lock before any answers. Static uses
its entire preregistered allocation, while dynamic can stop early; report actual
question counts and token cost alongside accuracy. This shared-checklist comparator
does not by itself replicate Xie's method. Attribution accuracy still needs held-out
annotation evaluation; passing code tests is not evidence of improved accuracy.

`qa_results.json`, per-case `record.json` and `attribution.json` contain final
per-code findings. `stage_progress` and per-probe `blind_screen` explain why asking
continued/stopped. A code's `probe_ids` links every relevant actual question; the
HTML shows multiple investigated codes per question and independent stage results.
Question generation, answers, screens, reviewers and evaluator models/usage are saved.

### Measuring agreement without feeding labels to B2

`evaluate_attribution.py` is a separate offline command. Only this evaluator reads
human decisions; model generation, screening and attribution do not import it.
Its default reference is the 2-of-3 majority of KH/PS/WN on completed, eligible
reviews with the same rubric. It also reports each annotator separately on the
same cohort. Missing/special/incompatible decisions are listed as skipped, not
silently converted into negative labels. Unknown predictions count as missed
labels when the human reference is positive.

```powershell
python -B -m Question_generation.B2.evaluate_attribution `
  --run-dir result/question_generation/raptor_b2_stage_adaptive_v2_3 `
  --annotations-dir Annotate_result/Raptor `
  --output result/question_generation/evaluation/stage_adaptive_v2_3.json
```

The target is positive-label recall >50% per stage, with precision >50% to prevent
simply predicting every code. Precision, recall, F1, exact set match, unknown rate
and individual missed/extra labels are recorded. Stages with no reference-positive
labels have undefined recall, not an automatic pass. Exactly 50% is not >50%.
Raw accuracy over mostly absent E-labels is not the primary success measure.

By default later-experiment positives are excluded from original-execution scores.
`--scope saved-record-proxy` permits an explicitly exploratory comparison with
original-turn annotations; it is NOT same-execution attribution accuracy.
The C11/C15/C17 examples have already been used for development, so their scores
are development diagnostics. Use unseen conversation IDs (shared across methods
kept in one split) and matched static/dynamic models, evidence, rubric and budget
for the research comparison. A >50% development score is not a held-out result.
Offline evaluation files must be outside the model run directory.

Current access policy: `gold_blind_interview_v1`. The question generator,
question reviewer and diagnostic answerer receive only observed records: the
user question, original RAG answer, history, selected context and available
retrieval/index logs. They do not receive gold answers/documents, task
answerability, gold-ID match metrics, human labels or gold-aware judge findings.
An observed passage may independently contain the same text as a gold passage;
it remains usable without revealing its gold status.

Dynamic questions adapt to earlier **unverified blind diagnostic answers**,
including abstentions. Evaluator verdicts never determine which earlier answers
are shown. Static questions are all locked before answering. Only the all-types
evaluator (or the targeted mode's final classifier after the interview) can use
gold. This allows gold to assess the probes without suggesting their targets.

Use a NEW output directory for the new protocol. Existing reference-assisted
pilot questions remain historical results and cannot be relabelled gold-blind.
Original RAG outputs, MTRAG judgments and human annotations need not be regenerated.
Later sections describe the earlier pilots where explicitly stated; their old
interviewer/reference-access descriptions do not apply to current model inputs.

### All-types coverage following the annotation workflow

Use `--coverage all-types` when each failure mechanism must be investigated,
instead of letting the targeted six-probe interview choose only a few issues.
The new mode uses the shared **annotation taxonomy definitions**, never the
per-turn human decisions. This is a different, explicitly versioned protocol:
it does not silently substitute the older classifier's numeric E7/E8 rules for
the annotation rubric's semantic selection checks.

| Stage | Checks | Evidence given to the evaluator only |
| --- | --- | --- |
| Chunking | E1–E3 | Question, explicit original indexed chunks/source boundaries, gold documents |
| Retrieval | E4–E6 | Question/history, retrieved passages, gold documents |
| Reranking | E7–E8 | Question/history, matching before/after retrieved and selected passages, gold documents |
| Generation | E9–E16 | Question/history, original RAG answer, original selected context, gold answer |

The interviewer/answerer gets each row WITHOUT gold or task answerability;
the independent evaluator gets the full pack. A mismatch with optional gold
detail does not prove failure. Missing references do not determine question coverage.
For E9, corpus unanswerability and an observable unclear request are separate
bases; missing selected support alone does not prove corpus unanswerability.
For E4, a positive missed-retrieval attribution needs indexed availability and
candidate-pool completeness. E7/E8 inspect useful evidence loss and irrelevant
selection directly; they are not gated on a previous positive retrieval answer.
The matched saved pair can be examined provisionally even when original logs
are missing; its findings do not become original-run causal labels.

Every E1–E16 entry ends as `supported`, `not_supported`, `not_applicable` or
`unknown`, with its evidence scope, reason and linked probe. Missing evidence
does not become a negative result. Currently, E1–E3 and E11 have insufficient
boundary/knowledge-origin records in these RAPTOR examples, leaving **12
testable question types per turn**. All 16 are still recorded in the report.
The 6-question cap cannot cover those 12 individually, so all-types mode defaults
to 16 slots and rejects an insufficient cap before any API call.

```powershell
python -B -m Question_generation.B2.evidence_guided `
  --input Failure_data/Raptor.json `
  --output-dir result/question_generation/raptor_b2_gold_blind_3 `
  --conversations 3 `
  --coverage all-types `
  --include-saved-experiment `
  --max-questions 16 `
  --model openai/gpt-6-luna `
  --reasoning-effort low
```

Add `--dry-run` to prepare the evidence/coverage report without model calls.
This mode makes more calls than the six-probe pilot. It keeps generation,
question review, scoped answering and independent evidence/type review, with
bounded repair and administrative uncertainty on invalid replies. The
`--classifier-model` setting selects the type-review judge; there is no extra
legacy final-classifier call. The final result groups independent scoped type
findings and does not infer a single original causal primary.

This is **coverage-constrained dynamic questioning**: the type checklist is
shared, while each question's wording uses actual earlier blind observations.
For a matched static condition, use `--strategy static` and a separate output
directory. All its questions and question reviews finish before any answers;
both conditions use the same rubric, evidence, model roles and budget. Compare
these matched protocols with held-out labels; an improvement over an old run
would confound questioning changes with changed rubric/access.

`coverage_plan.json` records all 16 initial statuses; `qa_results.json` and the
per-case records contain `failure_type_coverage` after testing. The HTML shows
the four-stage summary and **Coverage of all 16 failure types**, with question
links and unknown reasons. Existing targeted/claim-check results stay unchanged.

Use this mode for the proposed failure-attribution workflow. The older preview
and saved-context pilot remain available with their original no-gold behavior.

The new workflow is inspired by the adaptive follow-up process in
[Kim et al. (2025)](https://aclanthology.org/2025.findings-acl.1357/). This is a
RAG adaptation, not a replication of that paper or of Xie's static method.

1. Load each original failed turn: question, answer, conversation history,
   selected context, explicit original candidates, gold answer and gold passages.
2. Identify material factual uncertainties without assigning an error type.
3. Generate and independently review one question against a named evidence scope.
4. Answer using **only that scope**, then independently review whether the quotes
   support the answer. A quote match alone does not establish entailment.
5. Use the actual answer and verification to choose a new target/scope comparison,
   or stop. Each target/scope pair is investigated once; the default cap is three,
   configurable up to six.
6. Send original evidence and the diagnostic Q&A to the existing evidence-first
   E1–E16 classifier. Its validation, answerability assessment and bounded review
   stay in `failure_classification/errorclassification/`.

The planner now starts from the **original question and RAG answer**, using history
to interpret the current turn. Each generated question records a `check_type` and
an `anchor` containing an exact quote from the original question or answer. Gold
can help assess a relevant uncertainty but cannot supply the anchor or introduce
an extra user requirement. No per-turn annotation labels are loaded.

Prefer direct diagnostic comparisons, adapted to the actual input:

- “Do the selected passages support the answer's claim that [specific claim]?”
- “Does the answer address the current follow-up [specific need], or mainly the previous question?”
- “Does the answer omit the requested [essential detail] that the selected context supplies?”

The new `answer_support` scope includes source-labelled original question, original
answer and selected passages. The original answer identifies a claim; only the
appropriate source evidence can support it. Substantive comparisons and supported
verifier decisions require separate answer/context quotes when context is nonempty.
The `turn_alignment` scope includes the current question, history and original
answer, with separate current-question/answer quotes required. Neither scope
includes gold references or later retrieval experiments. A supported diagnostic
conclusion can correctly report that an original claim is unsupported.

The reviewer rejects generic inventories of passage/answer contents when a direct
comparison can investigate the same uncertainty. Later questions use the actual
comparison result and its verification, rather than following a fixed checklist.
Older results remain unchanged. Changed prompts and scopes require a new output
directory, such as `raptor_b2_routed_3` below.

### Retrieval and selection checks

Add `--include-saved-experiment` to inspect the later retrieval/reranking records
saved in `Failure_data`. This enables four check types: `retrieval_coverage`,
`retrieval_relevance`, `selection_retention`, and `selection_precision`. Questions
still anchor in the original question or RAG answer, never human error labels.
After a material support gap, the planner can inspect whether evidence was
retrieved and whether selection retained it, using actual verified probe answers
to choose the next check. The budget is a cap, not a required question count.

The current protocol (`conditional_evidence_v1`) enforces routing in code:

1. Identify atomic information needs using the original question, RAG answer,
   history and original evidence. Later experiment content is withheld from this
   initial assessment, so it cannot define the original user need.
2. Independently verify a retrieval probe with structured coverage: `sufficient`,
   `partial`, `none` or `unknown`. Useful passages need exact candidate IDs and
   supporting quotes; reference passages cannot count as retrieved support.
3. Allow a dynamic selection check only after a supported sufficient/partial
   retrieval finding for the **same target and execution**. For partial coverage,
   inspect the supported fragment. None/unknown blocks that selection check;
   other generation or evidence checks remain available.
4. Check selected coverage for the same information need, including equivalent
   evidence under different IDs. Losing an ID and losing information are distinct.

These structured fields extend the existing verifier response and introduce no
additional model-call stage. Unsupported/uncertain diagnostic answers cannot
unlock a selection check and are excluded from original classifier evidence.
They remain visible in the transcript with their reviews. Probe citation IDs
retain their original transcript numbering after filtering.

If a verifier reply fails quote/source/schema validation, its single repair
receives an explicit citation contract: required sources, allowed scoped IDs,
and candidate-answer citations to independently check. Validation rules stay
strict. If both replies are invalid, B2 records administrative `uncertain`
verification (`unknown` stage coverage), flags partial diagnostics, and continues.
No invalid reply can unlock selection or support original attribution. Each
`cases/case_*/probe_N_verification_failure.json` stores raw replies, validation
errors and request/cache metadata; the transcript/HTML identifies the fallback
as a validator outcome rather than a model verdict. Summary JSON counts failures.
Transport/service errors still stop with a retryable checkpoint.

The known earlier `raptor_b2_routed_3` implementation can resume in the **same
folder** after this recovery-only fix. All evidence, models, prompts, budgets and
classifier settings must match. `compatibility_history.json` preserves its old
manifest and records the repair/recovery change. Completed verifications and
saved questions/answers are reused; only unfinished verification and subsequent
work proceed. No new folder or replay of answered questions is needed for this fix.

Alignment reviews separately record the current requested information, the
information actually answered, whether the follow-up was acknowledged, and
`addresses`, `partially_addresses`, `substitutes` or `unclear`. Acknowledgement
alone does not establish resolution; a relevant partial response does not
automatically establish substitution. These observations go to the existing
classifier without forcing E14 or copying any human annotation.

The HTML shows why selection checks were allowed/blocked and retains structured
findings under **Review & evidence**. `qa_results.json` includes `routing_ledger`.
The static condition still generates/reviews every question before answering;
its upfront selection questions can be neutral conditional checks without an
earlier retrieval answer. This preserves the static/dynamic distinction with
matched references, budgets, answerer, verifier and final classifier.

`retrieval_review` and `selection_review` concern original logs when available.
`experiment_retrieval` and `experiment_selection` concern a separate later saved
execution. Selection comparisons require distinct current-question, retrieved,
and selected quotes when the lists are nonempty. Reference-coverage checks also
require reference quotes. Semantic reviewers must inspect equivalent useful
evidence; matching passage IDs alone does not establish relevance or a failure.

Before pairing later records, B2 checks turn/method/query identity, candidate
membership and ranks, selected cutoff/order and text. File hashes are checked
separately. In the current three RAPTOR cases, record membership matches but
candidate-file hashes differ, so exact file lineage remains unverified.

The HTML and `qa_results.json` separate `final_attribution` of the original
answer from `saved_experiment_findings`. Later experiment Q&A is excluded from
the original classifier input. The latter findings include mechanical reference
passage counts and provisional E7/E8 count indications; they are not accepted
document-level labels, semantic judgments, or evidence of original causation.
For C15, the saved experiment retrieved 3/3 reference passage IDs, retained one,
and dropped two. That suggests inspecting selection, but sufficient equivalent
evidence could still be present. Original retrieval/reranking logs remain missing.

Gold answer/docs are evaluator references. Human error labels remain held out.
Keep the taxonomy fixed for evaluation: annotation and classifier E7/E8 rules
currently differ in semantic versus numerical criteria. Increasing the budget
cannot resolve that definition difference or reconstruct missing historical logs.

Questions address a **record analyst**, not a new execution of RAPTOR. They can
ask what a saved passage supports or what the original answer states. The analyst
does not know the original model's internal reasoning. Gold is permitted for the
interviewer/evaluator, but is never promoted into original generator input.
Human failure labels, annotator information and previous classification results
are excluded. Held-out human labels belong only in later accuracy evaluation.

The failed-turn cohort already came from the saved MTRAG judging/review workflow.
This command does not rerun MTRAG or treat its answer-quality judgment as a failure
cause. The final attribution is produced by the separate E1–E16 classifier.
The original gold answer is not used as the reference answer to every new probe;
each scoped probe answer is checked against its own recorded evidence.

**Important for the current Failure_data export:** `retrieved_documents`,
`retrieval_experiment` and `reranking_experiment` describe later experiments.
They are excluded from historical attribution. Original retrieval is loaded only
from `original_retrieved_candidates`, currently null for these three RAPTOR cases.
Missing original logs stay unknown; they do not prove missed retrieval or reranking.
Original selected context and available references can still support other checks.

Prepare three conversation IDs without API calls:

```powershell
python -B -m Question_generation.B2.evidence_guided `
  --input Failure_data/Raptor.json `
  --output-dir result/question_generation/raptor_b2_routed_3 `
  --conversations 3 `
  --include-saved-experiment `
  --max-questions 6 `
  --reasoning-effort low `
  --dry-run
```

With your OpenRouter environment configured, run the interview and classifier:

```powershell
python -B -m Question_generation.B2.evidence_guided `
  --input Failure_data/Raptor.json `
  --output-dir result/question_generation/raptor_b2_routed_3 `
  --conversations 3 `
  --include-saved-experiment `
  --max-questions 6 `
  --model openai/gpt-6-luna `
  --review-model openai/gpt-6-luna `
  --answer-model openai/gpt-6-luna `
  --classifier-model openai/gpt-6-luna `
  --reasoning-effort low
```

After running, open `viewer.html` in the new output directory. The left column
shows the original question/answer and final classifier result; the right shows
each generated question, evidence scope, diagnostic purpose, answer and independent
verification. `qa_results.json` contains the Q&A and final attribution in JSON.
`cases/case_001/` etc. contain `record.json`, `classification_input.json`,
`attribution.json` and `attribution_audit.json`. `request_cache.json` preserves raw
model replies by request hash; `usage_attempts.json` tracks actual calls and tokens.

The first `raptor_b2_stage_checks_3` run completed attribution but all three
interviews exhausted question-review drafts (C11: four probes, C15: one,
C17: three). In particular, the reviewer incorrectly demanded selected evidence
for retrieval-only checks. The v2 reviewer receives an explicit per-scope contract:
candidate coverage/relevance does not require selected passages; selection
retention/precision does. Rejected drafts do not count as investigated pairs,
and unsupported probe answers must not become established planning premises.
These changes do not force acceptance or fill the budget. Console output now
shows interview partial/finished status and its stop reason beside attribution.
That v2 run remains a separate paid result. The current conditional-routing
protocol requires `raptor_b2_routed_3`; do not resume either old stage run with
changed prompts, structured reviews or routing rules. All old results are kept.

Compatible runs resume completed work and pending answers/verifications. Changed
inputs, settings, prompts or implementation require a new output directory.
Errors preserve partial work and do not count as completed attribution.
Existing preview and saved-context results are not converted or overwritten.

If independent question review rejects all three drafting attempts, the interview
now ends with `diagnostics_partial: true` and `stop_reason: question_review_exhausted`.
Accepted Q&A are retained, and the classifier runs on the original evidence plus
the supported original-record probe findings. This is not recorded as a reviewer-approved stop, and it
does not establish that every uncertainty was resolved. Reports expose the partial
status and rejected-draft audit. The question budget is a maximum, not a quota.

The earlier crash `Question drafts exhausted independent review; diagnostic work
remains partial` was recoverable using the recovery-only version in the same
output folder. This stage-aware scientific change needs a new folder; do not
resume old claim-check results with changed prompts/scopes. Within an unchanged
run, rerun the same command:
completed cases are reused, and the interrupted case keeps its accepted answers
and resumes at attribution. A narrowly checked compatibility upgrade preserves the
old manifest in `compatibility_history.json`; changed data, prompts, models or
budgets still require a new output directory. Transport and answer/verification
errors remain errors and preserve pending work for retry.

For a matched static comparison, repeat the command with `--strategy static` and
a different `--output-dir`, for example `result/question_generation/raptor_static_claim_checks_3`.
Static generation and question review finish **before any probe answers**. Both
conditions use the same reference access, scoped answerer, verifier, question cap
and final classifier. `--strategy none` provides an original-evidence-only baseline
with the same final classifier. This mode skips the interview assessment and probes.
Keep models and budget settings fixed and report actual tokens and unresolved cases.

Live runs make additional model calls: assessment, planning/review, scoped answers,
verification and final classification. No accuracy improvement is claimed until
the resulting labels are compared with held-out human annotations. The HTML
distinguishes diagnostic observations from final classifier output.

## Adaptive saved-context pilot: three RAPTOR conversation IDs

This command runs the full planning/answering loop, rather than stopping after a
first-question preview. New answers are generated by an OpenRouter model using
the original turn's frozen selected passages. They are **not fresh RAPTOR answers**,
and there is no new retrieval. Gold answers, gold documents, human labels, and
later retrieval-experiment results are excluded from this pilot.

With your OpenRouter key and endpoint configured in the same terminal:

```powershell
python -m Question_generation.B2.saved_context `
  --input Failure_data/Raptor.json `
  --output-dir result/question_generation/raptor_b2_saved_context_3 `
  --conversations 3 `
  --model openai/gpt-6-luna `
  --review-model openai/gpt-6-luna `
  --answer-model openai/gpt-6-luna `
  --reasoning-effort low
```

Selection uses the first three distinct conversation IDs in file order and all
retained failed turns belonging to those IDs, with their saved history. To choose
specific IDs, repeat `--conversation-id ID`. Add `--dry-run` to prepare inputs
without any API calls. The first three IDs in the current RAPTOR file have one
retained failed turn each.

Each failed turn can produce up to three Q&A pairs. The planner can stop early
when no useful distinct target remains; three is a cap, not a quota. The answering
model receives the original history and completed diagnostic Q&A, but must use
only the saved passages as factual evidence. Answers require exact passage quotes
or an explicit abstention when evidence is insufficient. Quote validation checks
that citations exist; it does not independently establish semantic correctness.
The next question uses the actual generated response. No mock answers are used
when running the command above.

Outputs:

| File | Contents |
| --- | --- |
| `qa_results.json` | Compact view grouped by conversation ID: original failed turn and `diagnostic_qa` with each generated question, answer, abstention flag, and citations |
| `conversations.json` | Full grouped records with source context, question reviews, and answer traces |
| `diagnostic_results.json` | Full flat case records |
| `inputs.json`, `selection.json` | Sanitized evidence, chosen IDs/turns, source hash, and explicit pilot limitations |
| `summary.json`, `model_settings.json` | Completion counts, partial cases, models, reasoning settings, and prompt/token settings |
| `usage_attempts.json` | Model calls and token usage by role for each invocation, including resumes |
| `cases/case_001/` etc. | Individual checkpoints and raw answer attempts for audit/recovery |

Rerunning the same command resumes compatible checkpoints and reuses completed
probes. Changed input selection, evidence, prompts, or model settings require a
new output directory. The earlier preview files remain separate. Model and
network errors preserve partial work; inspect `partial` and the stopping reason
instead of assuming every completed loop supplied sufficient evidence.

The pilot adds answering calls to generation and review, so it costs more than a
first-question preview. It tests adaptive diagnostic interaction with fixed
evidence. It does not test fresh retrieval, historical RAPTOR equivalence, or
failure-attribution accuracy, and is not the final B0/B1/B2 experiment.

## Budget model on OpenRouter

The default question generator and reviewer are both `openai/gpt-6-luna`.
Luna requests use `reasoning_effort: low` to balance reasoning and token use.
Generation and review retain their existing 2,000- and 4,000-completion-token caps.
This is a starting configuration, not a measured quality result on this dataset.

OpenRouter lists standard prices of $0.10 per million input tokens and $0.50 per
million output tokens as checked on 2026-11-22; caching, reasoning, retries, and
provider/platform charges can affect the total. Source:
<https://openrouter.ai/openai/gpt-6-luna>.

In the same PowerShell terminal used for B2:

```powershell
$env:OPENAI_API_KEY = "YOUR_OPENROUTER_API_KEY"
$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"

python -m Question_generation.B2.preview `
  --input Failure_data/HippoRag.json `
  --output-dir result/question_generation/b2_preview_budget `
  --limit 1
```

`OPENROUTER_API_KEY` is also accepted. An OpenRouter key in either supported
variable selects OpenRouter automatically when `OPENAI_BASE_URL` is unset. If an
explicit URL still points at OpenAI, the program stops before sending the key
and prints the PowerShell command to correct it. Environment variables must be
set in the same terminal where Python runs.

For a comparison without optional reasoning, add `--reasoning-effort none` and
choose a new output directory. Use `--model`, `--review-model`, or
`DYNAMIC_QUESTION_MODEL` / `DYNAMIC_REVIEW_MODEL` to override model selection.
`DYNAMIC_REASONING_EFFORT` sets an explicit reasoning override. Overrides must be
supported by the selected models; non-Luna models receive no reasoning parameter
unless explicitly requested. Existing environment overrides take precedence over
the defaults in this folder.

Preview summaries and CLI checkpoints record model names, reasoning effort, and
token limits. Full B2 refuses to reuse checkpoints with different or unrecorded
request settings; use a new output folder or `--fresh` to archive and regenerate.
The same model reviewing its own questions is an automatic screening step;
retain human review on development cases before claiming quality or improvement.

## Run

From the repository root:

```powershell
python -m pip install ./Question_generation
python -m Question_generation.B2 --help
```

With a prepared input file, model access, and an importable backend adapter:

```powershell
python -m Question_generation.B2 `
  --input Failure_data/HippoRag.json `
  --output-dir result/question_generation/hipporag_b2 `
  --limit 1 `
  --model YOUR_QUESTION_MODEL `
  --review-model YOUR_REVIEW_MODEL `
  --rag-adapter your_adapter:ask_rag
```

The model names and `your_adapter:ask_rag` are placeholders for your models and
backend function. Load `OPENAI_API_KEY` in the
environment before running. The equivalent longer module command is
`python -m Question_generation.B2.dynamic_followup_q`.

Inputs are a JSON array with one object per original case:

```json
[
  {
    "query_id": "HippoRag:conversation-id#3",
    "question": "Original question",
    "original_rag_answer": "Original RAG answer",
    "conversation_history": []
  }
]
```

The CLI now loads `Failure_data/*.json`, annotation JSONL, and prepared B2 JSON.
It maps `Failure_data.case_id` to `query_id`, its `answer` to
`original_rag_answer`, and its `history` to `conversation_history`. For annotation
JSONL, it uses `rag_answer_final`; that format's `answer` is the gold answer and
is never used as a fallback. The ID, original question, RAG answer, history, and
saved generator-selected context are passed to B2. Human labels, annotator notes,
gold evidence, and later retrieval/reranking experiment records are excluded.

## Evidence-informed question selection

The generator and reviewer both receive `generation_context` and
`context_provenance` for the original evaluated turn. The loader reads the saved
`selected_passages`/`contexts` in Failure_data, `generation_context` in prepared
cases, or `reranked` in annotation JSONL. It preserves passage text, IDs, titles,
and order, while dropping unrelated metadata. Conflicting `selected_passages`
and `contexts` are rejected. `null` means unavailable evidence; `[]` means an
observed empty context. Historical index identity remains explicitly unverified.

The prompts prioritize a material unsupported assertion, constraint mismatch,
or requested omission observed by comparing the question, answer, and context.
They discourage generic evidence requests when a specific factual target is
available. For example, a probe can isolate whether an answer confused a product
launch with a partnership, without disclosing the expected date. The reviewer's
existing `reason` must briefly explain the gap and how the question could clarify
it. This is an LLM assessment, not an independently verified quality score.

No additional model call is added. Including context increases input tokens;
the budget models, reasoning settings, completion limits, and three-probe cap
remain the same. Selected context is not an original candidate pool or proof of
corpus-wide absence, and a fresh successful probe does not establish the original
failure stage. Missing context must remain unknown, not be treated as evidence
that the corpus lacks the answer.

This updates the question-selection component only. It does not add gold access,
run the final classifier, or establish an attribution accuracy improvement.

## Test inputs without model calls

```powershell
python -m Question_generation.B2.preview `
  --input Failure_data/HippoRag.json `
  --output-dir result/question_generation/b2_preview_context `
  --limit 1 --dry-run
```

Inspect `inputs.json` in the output folder. This command needs no key or backend
and generates no questions. The JSONL file
`dataset/singleturn/annotations_with_passages_final_answer.jsonl` is also accepted.

## Preview actual first questions

Load `OPENAI_API_KEY` in the environment. Run the same command without
`--dry-run`, adding `--model YOUR_QUESTION_MODEL --review-model YOUR_REVIEW_MODEL`.
The model names are placeholders for models available to your account or endpoint.
This command makes model calls for planning and question review; it makes zero
RAG calls and does not simulate probe answers. Without `--review-model`, preview
uses the question model for review too.

Open `preview_results.json` for the questions, categories, and reviewer decisions.
`summary.json` records model names, prompt fingerprints, and model call/token
usage and original-context coverage. Preview checks only first-question behavior. It does not establish that
later questions adapt well or that failure attribution improves. Choose a new
output directory for a new preview; existing results are preserved.

Prompts and inputs changed with evidence-informed selection. Preserve the older
preview as a comparison and use a new output folder (for example
`result/question_generation/b2_preview_context`). `--retry-errors` intentionally
cannot reuse records from the older question-only prompt/input configuration.
Full B2 checkpoints also check the original context and provenance before reuse.

If a preview fails because of authentication or a service error, fix the API
settings and repeat the command with `--retry-errors`. It archives the earlier
results and summary, reuses successful cases, and retries failed or unprocessed
cases only. Inputs, models, prompts, and token/reasoning settings must match.
The retry summary records usage for the current attempt; earlier usage remains
in the archived summary. Endpoint hosts are recorded without API keys.

## Judge question quality for this project

On representative development cases from all four RAG methods, have a human
reviewer mark each proposed question against these checks:

| Check | Pass condition |
| --- | --- |
| Materiality | Tests a concrete answer claim, a requested missing fact, or a necessary supporting fact |
| Scope | Preserves the relevant entity, time, units, and relationship |
| Neutrality | Does not assume the failed answer is true or reveal an expected gold answer |
| Focus | Has one factual target and enough context to stand alone |
| New information | Adds a useful approach rather than repeating an earlier probe |
| Adaptation, for full B2 runs | The next question responds to an actual earlier probe result |
| Stopping, for full B2 runs | Stops when useful approaches are exhausted and stays within the three-probe budget |

The built-in reviewer's acceptance is an automatic check, not an independent
quality score. Log rejected drafts and cases with `diagnostics_partial: true` or
`termination_reason: draft_retries_exhausted`; `status: complete` does not by
itself mean the evidence is sufficient.

For the project's main claim, compare B0, B1, and B2 using the same E1–E16
classifier and held-out human reference labels. Measure attribution accuracy/F1,
per-label support, unresolved cases, and actual calls/tokens. Keep related turns
and backend variants of the same conversation in one data split. A corrected
probe answer alone does not establish the original failure's cause. Keep later
retrieval-experiment results separate from original answer-generation traces.

The adapter accepts `question: str` and returns either nonempty response text or
an object with `answer` plus optional `retrieved_candidates`,
`generation_context`, and `pipeline_metadata`. The built-in default is
`Question_generation.B2.dragonball_rag_adapter:ask_rag`. It requires the separate
`rag-error-classification/` project at the repository root, its corpus, model
weights, and runtime dependencies; those assets are not bundled here. For the
four project methods, supply the corresponding original RAG backend.

## Saved results and existing behavior

Results go to `diagnostic_results.json` in the output directory. Existing
compatible checkpoints resume automatically; `--fresh` archives the old results
before regenerating. The default output remains `result/question_generation/b2`.

The planner receives original history, but `ask_rag` receives only the diagnostic
question. Backend conversation-state handling must be implemented explicitly.
Evidence verification is available through
`run_dynamic_method(..., verify_answer=runner.verify_answer)`; the CLI currently
enables question review but does not enable answer verification. Separating the
files does not change that behavior.

Legacy imports and the old
`python -m failure_classification.questiongeneration.dynamic_followup_q` command
forward here. When installing or copying these components to another project,
include/install `Question_generation/` to use those compatibility entry points.

## HTML result viewer

Open `result/question_generation/index.html` as the main entry point. Choose a
**Method** and result run at the top, then use **Method**, **Queue**, and
**Choose a conversation / turn** inside the report. **Previous / Next** and the
conversation sidebar let you browse individual results. Methods without saved
B2 reports are disabled; they are not generated or inferred from another RAG.
The selector distinguishes completed results from prepared inputs that have no
generated Q&A yet. **Show all** clears the conversation and question filters.

Retained RAPTOR folders include `raptor_b2_stage_checks_3` (the first upstream
run with partial interviews), `raptor_b2_claim_checks_3` (completed claim-check
results), and `raptor_b2_reference_3` (an earlier completed comparison run).
`raptor_b2_stage_checks_v2_3` contains the earlier scope-specific reviewer run.
`raptor_b2_routed_3` contains the current conditional-routing setup and remains
prepared only until its API interview is run. The entry page defaults to
the most recent recorded results; choose the new run explicitly to inspect its
prepared stage observations. Older
RAPTOR trials were removed; source data and code were not deleted.

**Why this attribution?** shows the saved status explanation, main-cause reasoning,
and evidence for each supported label. Related-question links distinguish an
explicit classifier citation from shared exact original evidence. Shared evidence
does not establish that a question caused the label or improved accuracy. The
report also lists the recorded probe findings and explains the status fields.
These are views of existing results; no new judgment or model call is made.
The annotation page and annotator records remain separate and unchanged.

Rebuild the entry page after adding or removing reports:

```powershell
python -B -m Question_generation.B2.build_result_index
```

Building a run's `viewer.html` also refreshes the entry page automatically.

Reports open with **All conversations and turns** selected. Conversation numbers
also fall back to the saved case metadata if the original source file is not
available. Result collection preserves matching records from existing aggregate
JSON when a per-case checkpoint is missing, and records that recovery in the
summary. Wrong case identities, evidence or budgets are rejected before export.

If both checkpoint folders and aggregate entries were lost, an exact cache-only
replay can restore missing cases without making model calls:

```powershell
python -B -m Question_generation.B2.recover_cached_run `
  --run-dir result/question_generation/raptor_b2_routed_3 `
  --input Failure_data/Raptor.json `
  --conversations 3 `
  --max-questions 6
```

This uses a surviving checkpoint to validate evidence, model settings and budget.
It replays only exact cached request hashes (including the recorded legacy answer
repair format), runs the normal validators/classifier, and stops on a cache miss
instead of calling an API. Missing cases publish only after all recoveries
succeed. `recovery/cache_replay_*/` preserves prior aggregate files, staged
checkpoints and a request-hash audit; surviving case outputs and the cache are
unchanged. Missing run metadata is reconstructed explicitly in that audit.
Retain per-case checkpoints, inputs and the manifest when a run must remain
resumable; HTML is a view of those records.

Every individual `viewer.html` now has **Choose result run** at the top, so a
directly opened report can switch to sibling runs without manually editing the
path. The same picker is hidden inside the index iframe to avoid duplicate
controls. Navigation works directly from local files, without a server or API.
The catalog includes completed/partial interviews, first-question previews and
prepared inputs. Preview pages explicitly show that no follow-up answer exists;
prepared pages do not invent questions. Saved JSON outputs are not modified.

The attribution summary uses four compact stage rows: **Chunking (E1–E3)**,
**Retrieval (E4–E6)**, **Reranking (E7–E8)**, and **Generation (E9–E16)**. Saved
supported labels appear in their stage. Missing records show **Insufficient
evidence**, which does not mean that stage succeeded. Later-experiment reference
counts and provisional signals are short notes inside the corresponding upstream
row, not original-run labels. Full explanations, related questions, quoted
evidence and execution provenance are collapsed under **Full reasoning, evidence
& provenance**. Grouping is display-only and never changes classifier output.

Rebuild all report HTML, including older preview folders, and refresh selectors:

```powershell
python -B -m Question_generation.B2.build_result_index --refresh-reports
```

Create a self-contained report for the current setup or completed run:

```powershell
python -B -m Question_generation.B2.build_viewer `
  --run-dir result/question_generation/raptor_b2_routed_3 `
  --source-data Failure_data/Raptor.json
```

Open `viewer.html` in that run directory. It shows the RAG method, conversation
number and ID, original turn, generated questions and answers, configured models,
and each question's recorded diagnostic target and review reason. The original
data question and RAG answer are visible at the top of each turn; each follow-up
repeats the original question and adds a plain-language purpose guide based on
its category. This guide is display text, not new LLM reasoning. Search and
filters help inspect questions; expandable sections contain history, saved
context, reviewer explanations, and cited evidence. The report uses existing results without API calls.
Each follow-up also shows its observed outcome, a tentative attribution lead,
and the next evidence comparison needed. These are display rules based on the
saved abstention flag, category, review, and exact quote matches against selected
passages; they are not E1–E16 classifier predictions or an evaluation against
static questions. An abstention alone cannot identify a retrieval failure.
Edit `build_viewer.py` to change its layout or displayed fields.

Each generated question has its follow-up answer directly below it, labelled with
the answering LLM and saved-evidence scope. Cards also show **Focus**, **Why**,
**Finding**, and **Next check**. Diagnostic targets, planner/reviewer explanations
and exact citations are under **Review & evidence**. The existing reference
run also has `viewer_notes.json` with short display-only summaries. These summaries
do not change model outputs or classifier evidence. Each is tied to the exact
probe fingerprint and is ignored if its underlying answer or review changes.
Other runs use a short category guide and an extract of the recorded review.

## Offline checks

From the repository root:

```powershell
python -B -m unittest failure_classification.tests.test_b2_evidence_routing failure_classification.tests.test_b2_stage_evidence failure_classification.tests.test_b2_evidence_guided failure_classification.tests.test_b2_result_viewer failure_classification.tests.test_b2_attribution_viewer failure_classification.tests.test_b2_saved_context failure_classification.tests.test_b2_context_generation failure_classification.tests.test_b2_api_routing failure_classification.tests.test_b2_model_defaults failure_classification.tests.test_b2_preview failure_classification.tests.test_questiongeneration_entrypoints failure_classification.tests.test_dynamic_followup_retries failure_classification.tests.test_diagnostic_verification -v
```

These checks use stubbed models/backends and make no paid inference calls.
