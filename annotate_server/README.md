# Annotation server

Run one server for annotation, overview, and agreement results:

```bash
python3 -B annotate_server/annotation_server.py
```

The default port is **8766**. With Remote SSH, forward remote port 8766 to local
port 8766. On Windows, use `annotate_server/START_LOCAL.bat`.

- Annotation runs: <http://127.0.0.1:8766/>
- Overview: <http://127.0.0.1:8766/review?dataset=RAG>
- Agreement results: <http://127.0.0.1:8766/results?dataset=RAG>

`RAG` is the default dataset. Raptor, Vector, and HippoRAG link to the same dataset
from their annotation pages. Historical `C_`, `convos_`, and `Conversation_`
datasets remain available in the selector.

## Add another RAG

Create `judge_run/runs/<RAG-name>/input.json` using the existing prepared-input
schema, with `metadata.rag` identifying the backend, and save judge output as
`out.mtrag.json` in that folder. The server discovers it automatically in the
run list, RAG overview, and agreement results. No Python mapping needs editing.

Exports use `Annotate_result/<RAG-name>/annotations_<RAG-name>_<PS|KH|WN>.json`.
Live annotation saves remain under the run's `annotations/` folder. In results,
choose the corresponding exported or live source.

Overview and exported results accept both JSON record arrays and schema-1 live
save objects with matching run/annotator ownership. Editing a live save object
backs up the original file and writes the normal exported record array.

For the current native Vector, HippoRAG, and Raptor runs, candidates come from
their own `dataset/multi-turn3/<backend>.jsonl`: 20 recorded retrieval chunks and
five selected generator chunks per turn. Evidence must match the RAG, domain,
conversation, task, turn, question, and answer. Refresh the page after a source
update; no import command is needed.

## Structure

| Location | Purpose |
| --- | --- |
| `annotation_server.py` | HTTP entry point, live page cache, and routes |
| `run_catalog.py` | Dataset discovery and shared reviewer names |
| `make_annotation.py`, `make_result_review.py`, `agreement_results.py` | Data and page generation |
| `annotation_store.py`, `result_store.py` | Validated atomic annotation writes |
| `corpus_store.py`, `source_documents.py` | Corpus and source-document lookup |
| `failure_taxonomy.py`, `conversation_numbers.*` | Taxonomy and stable conversation numbers |
| `templates/` | Shared HTML/CSS/JavaScript templates |
| `vendor/` | Bundled offline Markdown and HTML sanitization libraries |
| `tests/` | Regression checks and fixtures |
| `tools/` | Offline migration, export, and validation implementations |
| `docs/review-guide.md` | Detailed reviewer and historical-workflow reference |

## Offline maintenance

Use one entry point, with subcommand-specific help:

```bash
python3 -B annotate_server/manage.py --help
python3 -B annotate_server/manage.py review --help
python3 -B annotate_server/manage.py merge-conversations --help
```

Other commands are `import-first-turn`, `build-failures`, `validate-failures`, and
`export-raptor-failures`. Import/merge commands preview by default and require
`--apply` to write. These tools are separate from serving the live interface.

`build-failures` uses only the current `RAG` dataset and exported `Annotate_result`
decisions. A turn needs a saved incorrect judge result and E1–E16 decisions from
all three reviewers; any exclusion, no-failure, correct, uncertain, missing or
undecided review omits it. Records contain the complete matching native
`dataset/multi-turn3` generation/retrieval evidence and gold support, without
human annotation labels, notes, flags or quotes. `--replace` backs up the old
snapshot under `outputs/failure_data_backups/` before publishing. The Raptor
export command is an alias for this same current-RAG pipeline.

## Checks

```bash
python3 -B -m unittest discover -s annotate_server -p 'test_*.py' -v
```

Tests use temporary files and do not call the judge API. Browser checks run when
the required browser is available. See the [detailed guide](docs/review-guide.md)
for annotation rules, evidence handling, and backups.
