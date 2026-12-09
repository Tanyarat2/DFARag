# error_classification

Classifies **why an original RAG answer failed**, using the E1–E16 taxonomy. Our classifier is **ESEC**
(Evidence-Staged Error Classification).

## Start here

| Folder | Use it for |
|---|---|
| `ESEC/` | **Our classifier, one method, two modes.** Same engine (`evidence_staged_method/`), same E1–E16 definitions. |
| `ESEC/single_turn/` | **SESEC** (Dragon Ball). `run.py` runs + scores all 235 cases in one file; settings `conf/SESEC.yaml`. |
| `ESEC/multi_turn/` | **MESEC** (mtRAG) = engine + multi-turn changes swapped in at runtime. Settings `conf/MESEC.yaml`, prompt texts `prompts.py`, one file per RAG stage. |
| `ESEC/multi_turn/raptor/` | Raptor data prep (history sidecar), run scripts, findings. Outputs go to `result/error_classification/multiturn_raptor_20261207/runs/`. |
| `conf/` | **All settings:** `SESEC.yaml`, `MESEC.yaml`, `RAGEC.yaml` (edit these), `ESEC_frozen_versions.json` (ours_v2 option/engine-hash record used by U1). |
| `RAGEC/` | Baseline: the original RAGEC (paper code, unchanged, through `adapter.py`). |
| `evaluation/` | Dragon Ball split maker and scoring helpers. |

## Kept because other code needs them (do not move or rename)

| Folder | Why it stays where it is |
|---|---|
| `evidence_staged_method/` | The ESEC **engine**, shared by SESEC and MESEC. Its files are hash-locked (`error_classification/conf/ESEC_frozen_versions.json`) and the held-out score was made with them; U1, pair probe and B2-H import it by this path. The odd name is historical. Definitions: `taxonomy/labels.py`. |
| `evidence_staged_method/pilots/history_vector10_20261124/` | Test data for 3 engine tests (paths are fixed in the tests). The rest of the old pilots is in the trash. |

## Settings

All in `error_classification/conf/`. `conf/error_classification/config-classification.yaml` (project root) is only the engine's own old CLI default; the runners here don't read it.

Moved out on 2026-12-08 (restorable from `/disk/sp2026rageval/kh/Project/propose_method_trash_20261205/`):
old `multiturn_v1/` (now `ESEC/multi_turn/`), the old runner `comparisons/` + `dragonball_modified/` (DRAGon) + its 5 tests (`old_runner_comparisons_20261208/`), `optional/`, old A/C `pilots/`, `dragonball_evidence/`, `__pycache__/` folders.
