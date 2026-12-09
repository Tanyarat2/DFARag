# evidence_staged_method — our evidence-based failure classifier

For the separate, opt-in MTRAG target-turn path, see [MULTITURN.md](MULTITURN.md).
Its runner prepares records offline by default; model execution requires an explicit flag.

The shared mtRAG E9 correction of 26 November 2026 verifies current-task
answerability metadata and assesses response behavior with question context.
Legacy single-turn sentinel contracts remain supported. See [E9_POLICY.md](E9_POLICY.md)
for provenance, uncertainty, cache behavior and the A/C comparison limits.

This is the maintained implementation of our proposed method. It assesses the four RAG stages, validates findings, traces essential evidence and selects a primary failure. Classification policies, defaults and experimental feature flags are unchanged by the folder reorganization.

E4 was separately corrected on 2026-11-16: essential answer-evidence coverage now
decides missed retrieval. Equivalent and complementary retrieved evidence count;
missing annotated gold IDs alone do not establish E4. Annotated membership counts
remain under `retrieval_evidence_assessment.gold_chunk_recall`, for offline
classification/evaluation only. Follow-up question generation remains gold-blind.

## Start here

| File / folder | Purpose |
|---|---|
| `run.py` / `__main__.py` | Dataset CLI, configuration, saved inputs and result output |
| `pipeline/staged.py` | Main staged detection workflow |
| `pipeline/attribution.py` | Current primary selection and evidence/trace gates |
| `pipeline/record_classifier.py` | Public record-level API |
| `evidence/` | Essential-aspect mapping, source mapping, tracing and optional experiments |
| `prompts/stage_schemas.py` | Staged prompt builders and response contracts |
| `taxonomy/labels.py` | Our existing E1–E16 definitions and policies |
| `validation/` | Evidence validation |
| `answerability/` | Existing gold/RAG E9 rule and input-sufficiency assessment |
| `api/`, `configuration/`, `data/`, `reporting/`, `review/` | Transport, settings, records, results and bounded review |

Inspect CLI options without inference, from the project root:

```bash
python -m error_classification.evidence_staged_method --help
```

Run classification only when desired, with a fresh output directory:

```bash
python -m error_classification.evidence_staged_method \
  --engine staged --input /path/to/input.jsonl --output /path/to/new-results
```

The existing configuration remains in `conf/error_classification/`. Optional Phase 1.5/2 and other experiments retain their existing defaults. The existing legacy engine remains available because supported callers and tests still use it.

Canonical Python imports:

```python
from error_classification.evidence_staged_method import (
    InputRecord, EvidenceFirstFailureClassifier, StagedFailureClassifier,
)
from error_classification.evidence_staged_method.api.client import ClassifierRunner
```

Old Python imports resolve to these same module/class objects through the compatibility bridge. This preserves callers and mocking without maintaining a second active implementation.

## C1/C10 selection variants

C1 and C10 are the separately saved primary-selection experiments over this method's frozen accepted findings. Their unchanged reproducibility harness remains at `experiments/run_primary_c_pilot.py` and `extend_primary_c_full37.py`; they load the archived source revision recorded in their protocols. Moving the maintained method here does not silently promote C10, rerun it, or change the default selector. The shared detection and different primary predictions are documented in the saved comparison reports.

See [COMPONENTS.md](COMPONENTS.md) for detailed E9, retrieval/reranking and evidence policies, and [WORKFLOW.md](WORKFLOW.md) for the retained workflow guide. Diagnostic question generation remains separate in `question_generation/b1_xie_method/`.

## Prompt-size checks

Fresh requests record their messages/schema size, reserved output and safety
margin. Optional `--max-prompt-tokens` and `--context-window-tokens` configure
an input-estimate cap and a combined input/output context budget. The same fields
are accepted in single-turn YAML settings. `--prompt-safety-margin-tokens`
defaults to 1024. Output budgets, model selection and prompts are unchanged.

Counting uses one UTF-8 byte as one conservative estimated token, including JSON
message framing and response-format/schema text. It requires no tokenizer
downloads. This is not exact provider token accounting and can overestimate
substantially. Provider-specific formatting/tokenization may differ. No model
capacity is guessed, including for routers; without configured limits, sizes are
recorded with `status=limit_not_configured`, and no local size cap is enforced.
An explicitly configured context budget must leave room for the actual output
reservation and margin. No history, source evidence or schema is truncated.

Over-budget fresh requests raise `PromptBudgetExceeded` before the API call.
They are configuration stops, not failure labels or invalid-JSON repair attempts.
Valid cache hits remain usable without new model calls. Per-case logs are saved
in `prompt_size_checks/`; they contain counts and request hashes, not prompt text
or credentials. Multi-turn sizing details are also documented in [MULTITURN.md](MULTITURN.md).
