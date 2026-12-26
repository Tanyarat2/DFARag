# User guide

Run commands from the repository root with Python 3.10 or later. Enable UTF-8 mode on Windows with the
PYTHONUTF8 environment variable set to 1 before running commands. Preparation and
annotation use the standard library. Model execution requires API credentials.

    $env:PYTHONUTF8 = "1"

## Installation

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r failure_classification/requirements.txt

On Bash, activate with source .venv/bin/activate. Set OPENAI_API_KEY for the current
classifier and OPENROUTER_API_KEY for the judge. Set OPENAI_BASE_URL when using an
OpenAI-compatible endpoint. Keep keys out of saved configs and Git.

## Data collection and preparation

This repository consumes recorded outputs from external RAG backends. Store new
JSONL exports under dataset/. Each multi-turn row needs a conversation ID,
consecutive turn index, question, system answer, selected context and references.
Keep original retrieval candidates, reranking traces, query rewrites, task IDs,
domain and actual generator history. Evidence must match the original system and
turn. Current native traces are in dataset/multi-turn3/. Earlier RAG_N sources are
in dataset/multi-turn-n/. DragonBall uses
dataset/singleturn/annotations_with_passages_final_answer.jsonl.

The raw native files use raw_user_query and generation_passages. The generic
JSONL importer expects question and retrieved_passages, where retrieved_passages
means the selected generator context. Convert those fields explicitly and supply
matching answerability/reference information before using prepare_input.py on new
raw exports. For existing runs, use their prepared input.json as shown below.

    python -B judge_run/judge_mtrag.py --input judge_run/runs/Vector/input.json --dry-run

Full corpus search is optional for reviewing recorded passages. Follow
[corpus setup](corpora/README.md) or use corpora/INSTALL_CORPUS.bat on Windows.

## Judge answers

Validate a new run without inference first.

    python -B judge_run/judge_mtrag.py --input judge_run/runs/Vector/input.json --output runtime/judge/vector_new.json --base-url https://openrouter.ai/api/v1 --model qwen/qwen3-32b --api-key-env OPENROUTER_API_KEY --dry-run

Remove --dry-run to execute. This uses the configured API. Choose a new name for a
new source or configuration. The direct judge writes the --output file. To annotate a new run, create
judge_run/runs/<new-name>/ with input.json and its out.mtrag.json. See [judge instructions](judge_run/README.md) for
recovery and resume options.

The judge combines a normalized reference-based rating with RAGAS statement
support, adjusts for answerability and abstention, and flags scores below 0.7.
This selects answers for review. Failure classification assigns error labels.

## Annotate and check agreement

    python -B annotate_server/annotation_server.py

Open http://127.0.0.1:8766/. Windows users can also start
annotate_server/START_LOCAL.bat. Choose a dataset, run and reviewer. Inspect the
question, answer, history and original evidence before selecting failure labels.

| URL path | Purpose |
| --- | --- |
| / | Independent annotation |
| /review?dataset=RAG | Overview |
| /results?dataset=RAG | Current agreement |
| /results?dataset=RAG_N | Earlier RAG_N agreement |

Live saves are under judge_run/runs/<run>/annotations/. Exported decisions are
under Annotate_result/<run>/. Select the intended source in the agreement UI.
Export before moving work between machines. Stop the server with Ctrl+C.

Agreement computes binary Cohen's kappa per label. The displayed mean weights
defined label scores by how often either reviewer selected each label. Pairwise
eligible turn counts can differ. See the
[annotation guide](annotate_server/README.md) for label policies.

## Export failure cases

    python -B annotate_server/manage.py build-failures --help
    python -B annotate_server/manage.py build-failures --output Failure_data
    python -B annotate_server/manage.py validate-failures --output Failure_data

The current export requires complete reviewer decisions and selects the earliest
qualifying failure with matching native evidence. Excluded, missing or unresolved
reviews can omit a case. The earlier RAG_N selection policy is documented in
Failure_data/RAG_N/README.md. Replacing an existing export requires --replace and
creates a backup in runtime/failure_data_backups/.

## Run current classification

Edit failure_classification/conf/config-classification.yaml. Check the model,
input, output, endpoint, key variable, method and case limit. YAML paths resolve
from the YAML directory. CLI paths resolve from the current working directory.

    python -m failure_classification.experiments.run_document_threshold_pilot --config failure_classification/conf/config-classification.yaml

The default input uses the checked-in DragonBall file. Each run saves resolved
settings, predictions, evidence checks and usage. Choose a new output directory.

    python -m failure_classification.experiments.build_document_threshold_viewer --run-dir result/failure_classification/answerability_first_run

Open the generated viewer.html. The current classifier assesses answerability,
checks pipeline stages, validates citations and performs bounded review. B1/B2
conditions require diagnostic observations in prepared inputs. Classification
does not automatically generate questions. Input schemas are in the
[classifier guide](failure_classification/README.md).

## Generate probing questions

    python -m failure_classification.questiongeneration.xie_method --help
    python -m failure_classification.questiongeneration.dynamic_followup_q --help

B1 creates sub-questions and coverage checks. B2 collects follow-up replies through
a RAG adapter. The default DragonBall adapter needs the external
rag-error-classification project, its models, config and corpus. For another
backend, pass --rag-adapter module:function. Optional workbook examples need
Excel dependencies. See the
[question guide](failure_classification/questiongeneration/README.md).

## Saved results and earlier classifiers

| Folder | Records |
| --- | --- |
| results/B1_output | Static questions and coverage observations |
| results/Failure_output | Earlier B0/B1 comparisons |
| results/Failure_output_new | Later model comparisons |

Historical manifests can contain the original paths. Resolve them under the
corresponding results subdirectory. Human annotations and input traces remain in
their own folders.

The earlier engine remains under error_classification/ with its checksum lock and
original imports. Validate a single-turn run without inference using

    python -B -m error_classification.ESEC.single_turn.run run --output runtime/esec_preview

See the [earlier classifier guide](error_classification/README.md) for multi-turn
history sidecars, execution, finalization and scoring. Check that reference and
sidecar paths exist before executing those workflows.

## Offline checks and troubleshooting

    python -B -m unittest discover -s failure_classification/tests -t . -q
    python -B -m unittest discover -s annotate_server -p "test_*.py" -q

Activate the environment and install requirements if imports fail. For missing
RAG dependencies, install the external backend or provide your own adapter. For
missing evidence, inspect source records and manifests before inference. Use each
CLI's --help for recovery options. Preserve partial runs and resume through the
documented workflow. Keep related source conversations together in data splits.

## Cleanup verification

The current classifier suite passed all 149 offline tests with dependencies and
UTF-8 enabled. Nine failure-export tests passed, including snapshot replacement
and backup behavior. The judge prepared-input preview and the earlier ESEC
235-case preview completed without model inference. All 180 saved experiment
files moved into results/ were checked against Git, allowing checkout line endings.

The broader annotation checks still have failures involving historical fixtures,
older UI expectations and browser/GPU execution in this Windows environment.
The annotation suite is not fully passing. Details from the local check remain in
ignored runtime/annotation_checks.log. Local temporary tooling was backed up to
runtime/local_tool_backup_verified.zip before removal. These local records are
excluded from Git.
