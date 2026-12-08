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
| `reranking.py` | Reranking E7/E8 | Professor E8 rule (more than 50% of retrieved gold documents in the top 3); no E8 when E7 already explains it |
| `generation.py` | Generation | E12 extended (unnecessary abstention counts); unverifiable claim subjects set to null instead of failing the batch |
| `run.py` | entry | Hides the query rewrite (`hide_rewritten_query`), installs every MESEC change (always on; engine options in `CLASSIFIER_OPTIONS`), writes `mesec_manifest.json` |

Run (preparation only unless `--execute`; paid runs need the user's go and an approval file):

```bash
PY=.venvs/ragchecker-official/bin/python
$PY -B -m error_classification.ESEC.multi_turn.run              # prepare only, free
$PY -B -m error_classification.ESEC.multi_turn.run --execute    # paid (needs the user's go)
```
Input file, history sidecar, answerability tasks, model, budget and output folder are in the `run` section of
`error_classification/conf/MESEC.yaml`. Any flag typed in the terminal (e.g. `--output`, `--input`) overrides it. The API key is read from `.envrc`
automatically. Each run needs a new output folder: change `run.output` or pass `--output`.

Tests (synthetic only): `PYTHONPATH=. .venvs/ragchecker-official/bin/python -B -m unittest discover -s error_classification/ESEC/multi_turn/tests -t .`
