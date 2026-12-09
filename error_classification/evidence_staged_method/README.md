# evidence_staged_method: the ESEC engine (frozen)

The classifier engine behind ESEC. **Frozen as ours_v2 (2026-11-30):** every `.py` file outside `tests/` and
`pilots/` is checksum-locked in `error_classification/conf/esec_engine_lock.json`; U1 refuses to run if one changes
(`error_classification/ESEC/engine_lock.py`). Do not edit, add or delete engine `.py` files without the
user's OK and a new frozen record. Docs (`.md`) and tests are not hashed.

**You normally do not run this folder directly.** Use:
- SESEC, single-turn Dragon Ball: `python -m error_classification.ESEC.single_turn.run`
- MESEC, multi-turn mtRAG: `python -m error_classification.ESEC.multi_turn.run` then `... .finalize`
  (MESEC swaps its multi-turn changes in at runtime; nothing here is edited)

| Folder / file | What it does |
|---|---|
| `pipeline/staged.py` | Main flow (`StagedClassifier`): fact map -> fact trace -> stage checks -> validation -> main label |
| `pipeline/attribution.py` | Main-label rules (E9 shortcut, E1 anchor rule, E7 document rule) and the main-label model call |
| `pipeline/classifier.py`, `record_classifier.py` | Older engine + record-level adapter (still imported) |
| `taxonomy/labels.py` | E1-E16 definitions and stages |
| `evidence/` | Fact map (`fact_map.py`), E4 retrieval check, answer-to-source mapping, E10-E14 claim checks, multi-turn history and conversation scope |
| `validation/validator.py` | Citation checks; E7/E8 document-count rules |
| `answerability/` | E9 (unanswerable + substantive answer) and generator-input sufficiency |
| `prompts/` | Prompt builders and strict JSON schemas |
| `api/` | Model client, cache, spending guard, prompt-size budget, multi-turn runner |
| `configuration/` | YAML/CLI settings (`conf/error_classification/config-classification.yaml`) |
| `data/` | Dataset rows -> case inputs (`case_io.py`), mtRAG multi-turn rows |
| `reporting/`, `review/` | Result files and bounded review steps |
| `run.py`, `__main__.py`, `run_multiturn.py` | Engine CLIs (single-turn / multi-turn) used by SESEC/MESEC |
| `tests/` | 293 offline tests: `PYTHONPATH=. python -B -m unittest discover -s error_classification/evidence_staged_method/tests -t .` |
| `pilots/history_vector10_20261124/` | Fixture data for 3 history tests (keep) |
| `docs/` | Detailed design notes (older, kept for reference): `COMPONENTS.md`, `WORKFLOW.md`, `E9_POLICY.md`, `MULTITURN.md`, `folder_*.md` (old per-folder notes), `overview_2026-11.md` (old README, incl. prompt-size checks) |

The engine reads gold (gold docs, reference answer) for the fact map and E7/E8 counts; that is the same for B0/B1/B2.
Question generation must stay gold-free (separate code in `question_generation/`).
