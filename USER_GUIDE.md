# User guide

Run all commands from the repository root. Use Python 3.10 or later. The root
launcher uses the same Python interpreter for every tool and enables UTF-8 for
its child processes.

## Installation on Windows

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r failure_classification/requirements.txt
    python run.py doctor

If PowerShell blocks activation, use .venv\Scripts\python.exe in place of python.
On Bash, activate with source .venv/bin/activate. The doctor command checks the
interpreter, imports and example input files. All required dependencies must be
available before classification.

## Launcher commands

    python run.py --help

| Command | Purpose |
| --- | --- |
| doctor | Check local dependencies and example data |
| annotate | Start the annotation and review server |
| prepare | Convert a supported export into prepared judge input |
| judge | Preview or execute answer judging |
| export-failures | Build selected failure cases from human reviews |
| validate-failures | Check an exported failure snapshot |
| classify | Preview or execute current failure classification |
| viewer | Build a classifier result viewer |
| questions-static | Run static sub-question generation |
| questions-dynamic | Run dynamic question generation through a RAG adapter |
| check | Run classifier, annotation and judge test suites |

Use python run.py <command> --help for a tool's options. The launcher runs paths
relative to the repository root. Set OPENAI_API_KEY for the current classifier and
OPENROUTER_API_KEY for the judge. Set OPENAI_BASE_URL when your classifier provider
uses a compatible endpoint. Keep keys out of Git and saved configuration.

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

For a new export already matching the supported schema, prepare a new run folder.

    python run.py prepare --src path/to/export.jsonl --out judge_run/runs/my_new_run

Validate its prepared input before inference.

    python run.py judge --input judge_run/runs/my_new_run/input.json --dry-run --limit 1

    python run.py judge --input judge_run/runs/Vector/input.json --dry-run

Full corpus search is optional for reviewing recorded passages. Follow
[corpus setup](corpora/README.md) or use corpora/INSTALL_CORPUS.bat on Windows.

## Judge answers

Validate a new run without inference first.

    python run.py judge --input judge_run/runs/Vector/input.json --output runtime/judge/vector_new.json --base-url https://openrouter.ai/api/v1 --model qwen/qwen3-32b --api-key-env OPENROUTER_API_KEY --dry-run

Remove --dry-run to execute. This uses the configured API. Choose a new name for a
new source or configuration. The direct judge writes the --output file. To annotate a new run, create
judge_run/runs/<new-name>/ with input.json and its out.mtrag.json. See [judge instructions](judge_run/README.md) for
recovery and resume options.

The judge combines a normalized reference-based rating with RAGAS statement
support, adjusts for answerability and abstention, and flags scores below 0.7.
This selects answers for review. Failure classification assigns error labels.

## Annotate and check agreement

    python run.py annotate

Open http://127.0.0.1:8766/. If that port is occupied, choose another.

    python run.py annotate --host 127.0.0.1 --port 8767

Then visit http://127.0.0.1:8767/. Windows users can also start
annotate_server/START_LOCAL.bat. Choose a dataset, run and reviewer. Inspect the
question, answer, history and original evidence before selecting failure labels.

| URL path | Purpose |
| --- | --- |
| / | Independent annotation |
| /review?dataset=RAG | Overview |
| /results?dataset=RAG | Current agreement |
| /results?dataset=RAG_N | Earlier RAG_N agreement |

For routine annotation, open an individual run from the home page. The overview
loads evidence from the full dataset and can take longer on large collections.

Live saves are under judge_run/runs/<run>/annotations/. Exported decisions are
under Annotate_result/<run>/. Select the intended source in the agreement UI.
Export before moving work between machines. Stop the server with Ctrl+C.

Agreement computes binary Cohen's kappa per label. The displayed mean weights
defined label scores by how often either reviewer selected each label. Pairwise
eligible turn counts can differ. See the
[annotation guide](annotate_server/README.md) for label policies.

## Export failure cases

    python run.py export-failures --help
    python run.py export-failures --method Raptor --method Vector --method HippoRag --output runtime/failure_data_new
    python run.py validate-failures --output runtime/failure_data_new

Choose a new output directory each time. These three runs have current native
evidence and compatible annotation exports. SelfRAG also contains earlier C_ and
convos_ exports, so exporting every discovered run together can reject mismatched
annotation ownership. Select the intended runs explicitly.

The current export requires complete reviewer decisions and selects the earliest
qualifying failure with matching native evidence. Excluded, missing or unresolved
reviews can omit a case. The earlier RAG_N selection policy is documented in
Failure_data/RAG_N/README.md. Replacing an existing export requires --replace and
creates a backup in runtime/failure_data_backups/.

The checked-in Failure_data snapshot currently reports a changed gold_support.json
source hash. Use a fresh separately named export for current work. A historical
snapshot can only be validated against its recorded source versions. Do not
overwrite historical cases to resolve a provenance warning.

## Run current classification

Edit failure_classification/conf/config-classification.yaml. Check the model,
input, output, endpoint, key variable, method and case limit. YAML paths resolve
from the YAML directory. CLI paths resolve from the current working directory.

First validate one case without writing output or calling the model.

    python run.py classify --dry-run --limit 1 --output runtime/classification/run1

After checking the preview and setting OPENAI_API_KEY, run that case.

    python run.py classify --limit 1 --output runtime/classification/run1

For a full run, use --all-cases and a new output directory. The same settings can
be stored in failure_classification/conf/config-classification.yaml.

The default input uses the checked-in DragonBall file. Each run saves resolved
settings, predictions, evidence checks and usage. Choose a new output directory.

    python run.py viewer --run-dir runtime/classification/run1

Open the generated viewer.html. The current classifier assesses answerability,
checks pipeline stages, validates citations and performs bounded review. B1/B2
conditions require diagnostic observations in prepared inputs. Classification
does not automatically generate questions. Input schemas are in the
[classifier guide](failure_classification/README.md).

## Generate probing questions

    python run.py questions-static --help
    python run.py questions-dynamic --help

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

    python run.py check

The default check runs the classifier, judge, storage, export, agreement and HTTP
tests with model stubs and local temporary servers. It reports the browser checks
excluded from that run. To include installed headless browsers, run

    python run.py check --browser

The launcher returns a nonzero exit code if any included suite fails. Browser
checks can fail where GPU initialization or browser-profile cleanup is blocked.
Neither mode tests a paid API or live RAG model.

Activate the environment and run doctor if imports fail. Use a new output path if
classification reports an existing run. To resume judging, consult
python run.py judge --help for --resume-from and checkpoint options.

Some older classifier scripts use system-default encodings. Set UTF-8 explicitly
before invoking those scripts directly on Windows.

    $env:PYTHONUTF8 = "1"

The built-in live DragonBall adapter requires an external RAG project and models.
If these are unavailable, use a custom adapter. Inspect original evidence and
manifests before repairing missing-data errors. Keep related source conversations
together when creating evaluation splits.

## Verified local checks

The latest local audit parsed 217 Python files and checked links in 33 README and
guide files. No syntax errors or broken local Markdown links were found. The
default check passed 152 classifier, 98 annotation and 48 judge checks, including
two explicit skips. Six browser integration checks remain optional and encounter
browser/profile restrictions in this Windows environment.

The annotation server, individual run, overview, agreement page and conversation
API responded successfully. Judge and classifier dry runs completed without
inference. A separate current export validated 196 cases from Raptor, Vector and
HippoRAG. Paid API calls and the external live RAG backend were not exercised.
