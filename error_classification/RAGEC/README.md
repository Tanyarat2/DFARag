# RAGEC: the paper's original classifier (baseline)

Paper: "Classifying and Addressing the Diversity of Errors in Retrieval-Augmented Generation Systems" (layer6ai).

## Where things are

| What | File |
|---|---|
| **Original code (unchanged)** | `original_code/` = a link to `rag/dragonball_rag/autoeval/errorclassification/` (it lives inside the paper's RAG repo, so the real files stay there) |
| Prompts | `original_code/error_prompts.py` (stage prompts, `MultiStagePromptConstructor`) |
| Labels (E1–E16 definitions + stage) | `original_code/error_categories.py` |
| Step 1: gold chunks (10 votes, keep > 0.8) | `original_code/ground_truth_chunks.py` (its prompt is inside this file) |
| Step 2: key-concept check | `original_code/conceptvalidator.py` (its prompts are inside this file) |
| Step 3: stage rule + 10 stage votes | `original_code/rulebased_error_classification.py` |
| Helper (OpenAI call) | `original_code/utils.py` |
| **Our part** | |
| `adapter.py` | Feeds one Dragon Ball case to the original classes and prompts (no copy of the logic). Differences from the paper are listed at the top: luna for every call, `rag_answer_final` as the answer, majority vote over the 10 replies (the paper saves them without combining). |
| `run_ragec.py` | Standalone runner (resumable). |
| `error_classification/conf/RAGEC.yaml` | Model, endpoint, key name, case source, budget. |

RAGEC can also run next to ESEC: `python -m error_classification.ESEC.single_turn.run run --methods esec,ragec ...`

```bash
.venvs/ragchecker-official/bin/python -B -m error_classification.RAGEC.run_ragec \
    --mode dry-run|execute --cases all|ID,ID --output FOLDER
```
Saved RAGEC result (235 cases): `dataset/singleturn/RAGEC/ragec_gpt56luna_dragonball.json`; metrics in
`result/error_classification_other/ESEC_dragonball/metrics.md`. Tests: `tests/test_ragec_original.py`.
