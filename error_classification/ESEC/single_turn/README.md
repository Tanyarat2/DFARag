# SESEC: single-turn ESEC (Dragon Ball)

User decision 2026-12-08: for Dragon Ball there is no held-out/tuning split and no frozen-version check any more.
All 235 cases are one set, and this folder has one runner.

| File | What |
|---|---|
| `run.py` | Run + score in one file. Loads the 235 cases from `dataset/singleturn/annotations_with_passages_final_answer.jsonl` (human labels removed before classifying), runs ESEC (optionally also RAGEC), scores main-label accuracy, found-anywhere and macro P/R/F1. |
| `error_classification/conf/SESEC.yaml` | Model, budget, ESEC options (same as ours_v2). Edit freely. |

```bash
PY=.venvs/ragchecker-official/bin/python
$PY -B -m error_classification.ESEC.single_turn.run run   --output <new folder>                     # dry run (free)
$PY -B -m error_classification.ESEC.single_turn.run run   --output <folder> --mode execute          # paid, needs the user's go
$PY -B -m error_classification.ESEC.single_turn.run run   --output <folder> --methods esec,ragec    # also run RAGEC
$PY -B -m error_classification.ESEC.single_turn.run score --output <folder>
```

**Results:** `result/error_classification/ESEC_{dataset}/` (Dragon Ball: `ESEC_dragonball/`), each with `predictions.json`, `score.json` and `metrics.md`.

The engine is still `error_classification/evidence_staged_method/` (the classifier code itself).
The old runner `comparisons/.../run_comparison.py` compared ESEC, DRAGon and RAGEC with a split and frozen checks; it is no longer needed.

`chunking_labels.py`: free step after `run.py` that separates E1 from E3 and adds E2 (code rules, no LLM). Not part of
the published scores. Commands are at the top of the file; tests in `tests/`.
