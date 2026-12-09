# error_classification

Classifies **why an original RAG answer failed**, using the E1–E16 taxonomy. Our classifier is **ESEC**
(Evidence-Staged Error Classification).

## Start here

| Folder | Use it for |
|---|---|
| `ESEC/` | **Our classifier, one method, two modes.** Same engine (`evidence_staged_method/`), same E1–E16 definitions. |
| `ESEC/single_turn/` | **SESEC** (Dragon Ball). `run.py` runs + scores all 235 cases in one file; settings `conf/SESEC.yaml`. |
| `ESEC/multi_turn/` | **MESEC** (mtRAG) = engine + multi-turn changes swapped in at runtime (`run.py`), then the final step `finalize.py`, then `score.py`. Settings `conf/MESEC.yaml`, prompt texts `prompts.py`, one file per RAG stage. |
| `ESEC/multi_turn/{raptor,hipporag,vector}/` | Per-RAG history sidecar (`history_sidecar.py` builds it) and paid-run approval. Results: `result/multi_turn/b0/`. |
| `ESEC/engine_lock.py` | Checks the engine files still match `conf/esec_engine_lock.json` (used by the B0/B1/B2 condition classifier). |
| `ESEC/DEFINITIONS_vs_paper.md` | Our E1–E16 meanings vs the RAGEC paper. |
| `conf/` | **All settings:** `SESEC.yaml`, `MESEC.yaml`, `RAGEC.yaml` (edit these), `esec_engine_lock.json` (options + file checksums of the locked engine, esec_engine_v2). |
| `RAGEC/` | Baseline: the original RAGEC (paper code, unchanged, through `adapter.py`). |
| `evaluation/` | Dragon Ball split maker and scoring helpers. |

## Kept because other code needs them (do not move or rename)

| Folder | Why it stays where it is |
|---|---|
| `evidence_staged_method/` | The ESEC **engine**, shared by SESEC and MESEC. Its files are checksum-locked (`error_classification/conf/esec_engine_lock.json`) and the held-out score was made with them; The condition classifier, label pair probe and hypothesis probe import it by this path. The odd name is historical. Definitions: `taxonomy/labels.py`. |
| `evidence_staged_method/pilots/history_vector10_20261124/` | Test data for 3 engine tests (paths are fixed in the tests).  |

## Settings

All in `error_classification/conf/`. `conf/error_classification/config-classification.yaml` (project root) is only the engine's own old CLI default; the runners here don't read it.
