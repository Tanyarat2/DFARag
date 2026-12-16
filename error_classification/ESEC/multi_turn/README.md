# MESEC: multi-turn ESEC

MESEC = the frozen SESEC engine (`error_classification/evidence_staged_method/`, multi-turn entry `run_multiturn.py`)
plus the multi-turn changes below, swapped in at runtime. No frozen file is edited. Formerly called `mt_v1`
(old folder moved to `propose_method_trash_20261205/multiturn_v1_20261208/`).

**Settings to edit: `error_classification/conf/MESEC.yaml`** (run settings only: input, sidecar, model, budget, output). Every MESEC change is always on, fixed in code.
**Wording to edit: `prompts.py`** (every text the model sees that MESEC changes).

| File | RAG stage | What it changes |
|---|---|---|
| `prompts.py` | all | All MESEC prompt and definition texts |
| `resolver.py` | 0. resolve the need | Core need of the target turn only; earlier topics it does not refer to go to background |
| `retrieval.py` | Retrieval E5/E6 | Multi-turn E5/E6 definitions; optional recorded-query (rewrite) check, OFF now (`retrieval_query_fields` empty) |
| `reranking.py` | Reranking E7/E8 | During the run: professor E8 rule (no E8 when E7 explains it). Final: kept-gold E8 rule (`apply_e8_kept_gold`), replaces the run's E8 |
| `generation.py` | Generation | E12 extended (unnecessary abstention counts); unverifiable claim subjects set to null. Final: pure abstention E13 -> E12 (`apply_e13_abstention`) |
| `finalize.py` | after the run | The 4 adopted add-ons in order: E9 for PARTIAL (LLM) -> E8 kept-gold -> E13 abstention -> E12 coverage v2 (LLM). Writes `final_checks.json` + `predictions_final.json` |
| `conditions.py` | B0 / B0+B1 / B0+B2 | `run.py --condition B1|B2 --condition-evidence <packets>`: same advisory block as the single-turn condition classifier, on fact-trace / retrieval / generation prompts only. B0 (default) = unchanged MESEC |
| `score.py` | scoring | vs 2-of-3 human labels, E4-E16 |
| `history_sidecar.py` | input prep | Builds the history-exposure sidecar from a Failure_data file |
| `raptor/`, `hipporag/`, `vector/` | inputs | History sidecar + paid-run approval for each RAG |
| `run.py` | entry | Hides the query rewrite (`hide_rewritten_query`), installs every MESEC change (always on; engine options in `CLASSIFIER_OPTIONS`), writes `mesec_manifest.json` |

Run (preparation only unless `--execute`; paid runs need the user's go and an approval file):

```bash
PY=.venvs/ragchecker-official/bin/python
$PY -B -m error_classification.ESEC.multi_turn.run              # prepare only, free
$PY -B -m error_classification.ESEC.multi_turn.run --execute    # paid (needs the user's go)
```
Then the final step and scoring (final MESEC, adopted 2026-12-09):

```bash
$PY -B -m error_classification.ESEC.multi_turn.finalize --run <run> --input Failure_data/<RAG>.jsonl             # dry run, free
$PY -B -m error_classification.ESEC.multi_turn.finalize --run <run> --input Failure_data/<RAG>.jsonl --execute   # paid, small
$PY -B -m error_classification.ESEC.multi_turn.score --run <run> --labels dataset/final_annotate_result/final_annotation_<RAG>.json --predictions predictions_final.json --tag _final
```
Runs made before 2026-12-09 have the add-on outputs as separate files (`predictions_e9_e8rule_e13_e12v2.json` = final);
`finalize.py --reuse` rebuilds the same labels from them without model calls.

Input file, history sidecar, answerability tasks, model, budget and output folder are in the `run` section of
`error_classification/conf/MESEC.yaml`. Any flag typed in the terminal (e.g. `--output`, `--input`) overrides it. The API key is read from `.envrc`
automatically. Each run needs a new output folder: change `run.output` or pass `--output`.

Tests (synthetic only): `PYTHONPATH=. .venvs/ragchecker-official/bin/python -B -m unittest discover -s error_classification/ESEC/multi_turn/tests -t .`

## Finding a prompt
`prompt_map.py` names every LLM prompt by its job (STEP1_UNDERSTAND_REQUEST ... STEP9_FINAL_CHECK_E12_COVERAGE) and points at the file and function or text constant where each part is written. Print it with `python -m error_classification.ESEC.multi_turn.prompt_map`; `tests/test_prompt_map.py` checks it against prompts really sent (saved in `result/error_classification_other/comparison/classification_prompts/full_example/`).
