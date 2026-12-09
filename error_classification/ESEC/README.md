# ESEC (Evidence-Staged Error Classification)

One method, two modes. Both use the same engine (`error_classification/evidence_staged_method/`, checksum-locked)
and the same E1–E16 definitions.

| Mode | Folder | What is different |
|---|---|---|
| SESEC, single-turn (Dragon Ball) | `single_turn/` | The frozen engine (ours_v2) + professor E8 rule. `run.py` runs and scores all 235 cases; engine lock check is `../engine_lock.py`. |
| MESEC, multi-turn (mtRAG) | `multi_turn/` | Resolver (core need from history), E5/E6 wording, E4 gold-document rule, E12 extended, hidden query rewrite (swapped in at runtime), then `finalize.py` (E9 PARTIAL, E8 kept-gold, E13 abstention -> E12, E12 coverage). Run settings in `conf/MESEC.yaml`. |

Run MESEC: `python -m error_classification.ESEC.multi_turn.run ...` (see `multi_turn/README.md`).

`DEFINITIONS_vs_paper.md`: our E1-E16 meanings vs the RAGEC paper (arXiv 2510.13975v2).
