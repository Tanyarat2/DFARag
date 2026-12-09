# ESEC (Evidence-Staged Error Classification)

One method, two modes. Both use the same engine (`error_classification/evidence_staged_method/`, hash-locked)
and the same E1–E16 definitions.

| Mode | Folder | What is different |
|---|---|---|
| SESEC, single-turn (Dragon Ball) | `single_turn/` | Nothing: it IS the frozen engine (ours_v2). The folder only has a README and `run_heldout.sh`. |
| MESEC, multi-turn (mtRAG) | `multi_turn/` | Resolver (core need from history), E5/E6 wording, prof E8 rule, E12 extended, hidden query rewrite. Swapped in at runtime, always on; run settings in `conf/MESEC.yaml`. |

Run MESEC: `python -m error_classification.ESEC.multi_turn.run ...` (see `multi_turn/README.md`).
