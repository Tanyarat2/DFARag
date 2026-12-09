# RAG failure classification

This folder contains the current classification and question-generation workflows. You can copy or
push the whole `failure_classification/` folder into another project. Datasets,
API credentials, caches, saved results, old baselines and unrelated historical tools are
not part of this source package.

## What each folder does

| Folder | Purpose | Where to start |
|---|---|---|
| `error_classification/` | Classifier components grouped into named folders, each with its own README | `pipeline/classifier.py` |
| `questiongeneration/` | Your restored B1 subquestions, B2 follow-ups and diagnostic evaluation | `README.md` |
| `rag/` | Default Dragonball RAG adapter used by dynamic question generation | `dragonball_rag_adapter.py` |
| `evidence/` | Source/reconstruction helpers required by diagnostic search | `dragonball_reconstruction.py` |
| `conf/` | Editable model, failure-limit, path and run settings | `config-classification.yaml` |
| `experiments/` | The three current tools: run cases, review gold labels, build the viewer | `run_document_threshold_pilot.py` |
| `tests/` | Offline regression tests for this current workflow | Run the command below |

All E1–E16 classification components live in `error_classification/`. Use `FailureClassifier` for
prepared cases/conversations, or `EvidenceFirstFailureClassifier` for dataset
`InputRecord` objects; both use the same engine and rules.

## Install and run

From the project containing this folder:

```bash
python -m pip install -r failure_classification/requirements.txt
```

Alternatively, install the package with `python -m pip install ./failure_classification`.
Set `OPENAI_API_KEY` and, if needed, `OPENAI_BASE_URL` in your environment. An
existing parent-project `.envrc` is also supported; credentials are not included
in this folder.

Edit `conf/config-classification.yaml` to choose the model, `max_failures`,
`max_passes`, input/output paths, case limit/IDs, workers and API connection.
Then run:

```bash
python -m experiments.run_document_threshold_pilot \
  --config conf/error_classification/config-classification.yaml
```

The shipped config is also the default when `--config` is omitted. Relative
paths inside YAML start at the YAML file's directory. Paths passed as CLI flags
start at your working directory. CLI flags override YAML settings:

```bash
python -m experiments.run_document_threshold_pilot \
  --config conf/error_classification/config-classification.yaml \
  --model gpt-4o-mini --max-failures 1 --max-passes 2 \
  --input /path/to/annotations.jsonl --output /path/to/results/run1
```

`max_failures: 1` selects the primary only; larger values allow that many
supported labels. `max_passes` controls attribution passes (1 or 2); the
dataset/reference-based E9 request, when needed, is separate. Set `limit: null` or use `--all-cases`
for the full input. Each run writes `resolved_config.json` and records its
settings in the manifest. Use a new output directory for each run.

For models that require their default temperature, pass `--temperature-policy omit`
(or set `temperature_policy: omit` in YAML). For the project's Luna identifier:

```bash
python -m experiments.run_document_threshold_pilot \
  --engine staged --model gpt-5.6-luna --temperature-policy omit \
  --limit 10 --output /path/to/new-luna-run
```

The default policy is `send`, preserving existing requests. `omit` leaves the
temperature parameter out of the API call, records that policy in run settings,
and includes the effective setting in cache identity.

Review the original gold failure labels separately, then build the viewer:

```bash
python -m experiments.review_pilot_gold_labels \
  --run-dir /path/to/results/run1 \
  --input /path/to/annotations.jsonl

python -m experiments.build_document_threshold_viewer \
  --run-dir /path/to/results/run1
```

Open `/path/to/results/run1/viewer.html`. An older viewer such as `index5.html`
is optional historical context via `--historical-viewer`; it is not required.
The viewer is a local HTML file; `--site-directory` is optional for hosting.

Gold review also writes `gold_failure_comparison.md` and `.json`. These show the
gold-label verdict beside the classifier's actual selected failures and primary.
The reviewer's suggested alternative is a separate field; it never replaces the
classifier prediction. A questionable gold label does not mean the RAG answer is
correct, and no selected failure can still mean unresolved attribution.
Gold-label reviews are model-assisted judgments, distinct from classifier
predictions and not independently confirmed ground truth.

## Input data

The runner accepts JSONL or a JSON list. Original annotation rows supply:

- `query_id`, `question`, `answer` (reference answer), `rag_answer_final` (evaluated answer).
- `retrieved`: initial candidate chunks; `reranked`: actual generator-context chunks.
- `gold_documents`: reference documents; `indexed_reference_chunks`: indexed evidence.
- Optional history and provenance fields.

Chunks use `chunk_id` and `text`, with optional `doc_id`; reference documents
use `doc_id` and `text`. Missing evidence (`null`) is different from an observed
empty set (`[]`). The classifier can also accept prepared `case_id` /
`original_question` / `original_rag_answer` inputs directly.

Original `error_category` and `error_stage` are used only by the separate gold
review. They are removed from classification input. The runner stores the input
path in its manifest so review can locate it; `--input` can override that path.

## How classification works

1. Resolve applicable dataset answerability. mtRAG uses verified current-task metadata;
   absent/unverified/conflicting or partial status may remain unknown. Legacy
   single-turn datasets retain their documented sentinel convention.
2. For verified unanswerability, assess the existing RAG response with the original
   question and permitted dialogue, excluding current gold/documents/labels. Python
   applies the scoped assertion/qualification result. UNANSWERABLE alone does not
   assign E9; caveat presence alone does not exclude it. Uncertain behavior remains
   unknown. The authoritative validator rechecks the current policy/provenance.
3. Evaluate chunking, retrieval, reranking, and E10–E16 using their own evidence.
4. Validate citations and perform one bounded attribution review if necessary.
5. Save predictions, first-stage assessments, audit records and document metrics.

E9 can coexist with E10/E13. E4 requires an essential aspect supported in the index
but missing from complete initial retrieval; equivalent and combined support count.
Gold-chunk recall is diagnostic only; E7/E8 document thresholds are computed separately
from the causal primary. Unknown evidence remains unresolved. The workflow
prevents contradictory second E9 votes; it does not independently establish
that the model interpreted all source evidence correctly.

## Tests

Run from the parent project, or from anywhere after installing the package:

```bash
python -m unittest discover -s tests -t . -q
```

The tests use offline model stubs; they do not make live API calls.

## Folder organization

Inside `error_classification/`, code is separated into `pipeline`, `answerability`,
`prompts`, `taxonomy`, `evidence`, `validation`, `review`, `data`, `reporting`,
`api`, and `configuration`. Each README explains the files in that folder.
Use the public imports shown in the classifier README; old direct flat-module
imports now use the corresponding subfolder path.

## Question generation restored

`questiongeneration/` was moved to the project-level legacy archive during the
previous cleanup. It is restored as active source, together with the `rag/` and
`evidence/` helpers its dynamic workflow needs. See `questiongeneration/README.md`
for B1 and B2 commands, inputs and optional runtime dependencies. Install Excel
example support with `python -m pip install './failure_classification[excel]'`.
The built-in Dragonball adapter requires the separate RAG project and its assets;
a custom RAG adapter can be supplied instead.

Classification consumes supplied evidence/diagnostic records; it does not
silently run question generation. The six-category dynamic evaluator and the
E1–E16 classifier are separate workflows.

## Historical archive

Older baselines/comparisons, annotation app, configs, caches and saved results
remain outside this source folder in
`../legacy/failure_classification/project_cleanup_20261108/`.
Its manifest preserves original paths and hashes. Restored question-generation
files are active here; archive copies remain as historical snapshots.
`../legacy/failure_classification/organization_20261108/` records the module moves
and the restoration. `.gitignore` excludes secrets and generated outputs.

As of 2026-11-16, E4 follows essential-fact coverage, replacing the historical
100%-gold-chunk rule. `contains_gold_supporting_excerpt` and
`gold_supporting_excerpt_matches` only supply the separate `gold_chunk_recall`
diagnostic. Required answer information can be supplied by equivalent non-gold
chunks or complementary passages. E4 needs actual indexed support and complete
retrieval evidence of a missing aspect; unknown evidence remains unknown and
`no_source_support` does not establish E4. The staged engine reuses the shared
trace; the legacy engine uses its semantic assessor, including annotated cases.
E7/E8 keep their document thresholds; E9 follows the applicable dataset/reference policy and scoped response behavior.

## Shared-fact engine

The supplied YAML selects `engine: staged` for independent stage prompts and
claim/source checks. Select `engine: legacy` to compare the prior workflow. You can override it with `--engine staged` or
`--engine legacy`. The public legacy `FailureClassifier` API stays compatible;
`StagedFailureClassifier` is also exported explicitly.

The staged b0 workflow is: essential source facts → same-fact evidence trace →
independent chunking/retrieval checks → atomic answer-to-source mapping →
generation application/relevance judgments → validated labels and reasons.
The essential-fact mapping call sees the question, evaluator reference and source/index,
not the RAG answer or retrieved candidates. Later stages cannot invent extra
required facts. Equivalent support can be matched semantically, but each present
claim needs an actual-stage quote. Exact answer-span occurrences are traced in
Python, not voted on by the model. No error or single stage is assumed in advance.

The separate answer-source map sees only the existing RAG answer and actual
generator context/history. It splits factual assertions and records exact source
passages before error classification. A later judgment distinguishes no supplied
source (E10), misuse of supplied information (E13), and correctly applied supplied
facts that answer a different information need (E14). Optional background is not
E14. These records appear in `answer_source_map` and
`generation_claim_assessment`. This adds one staged request, normally seven total
including primary selection, or eight with the conditional E9 behavior check.

`essential_fact_map`, `fact_stage_trace`, `stage_audit` and `stage_validation_errors`
are saved with each result. Each phase uses temperature 0 and at most one repair;
this reduces sampling but does not guarantee deterministic or correct results.
E4 checks essential answer evidence, E7/E8 retain document thresholds, and dataset/reference-based E9
can coexist with independently established E10/E13. The staged engine currently
supports b0; the legacy engine retains b1/b2 diagnostic support. Saved human reviews
and Markdown reports are outputs/evaluation material and are never classification
rules or inputs.

The initial two ten-case experiments improved repeatability but still missed
important mechanisms. Do not treat schema-valid output or stable labels as
validated semantic accuracy. The legacy engine remains selectable for
comparison. The newer workflow still needs independent semantic evaluation. Staged calls require an endpoint supporting strict JSON
Schema structured outputs; compatible model/backend support must be checked.

Both engines report multiple stages through `selected_stages`,
`failures_by_stage`, `all_supported_failures`, and `stage_explanations`. The
record API now defaults to 16 semantic labels instead of one; an explicitly
requested single-label export still preserves all independent stage findings.
Select `engine: staged` (or `--engine staged`) for the short independent stage
prompts and explicit generation claim/source assessment. The legacy engine is
retained as a comparison option; the original sibling project is not modified.
