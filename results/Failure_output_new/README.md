# Failure classification results, new models (2026-12-18)

The same classifier (ESEC: MESEC for multi-turn, SESEC for single-turn) runs under each condition. B0 and B1 differ only in the extra evidence the classifier gets:

- **B0**: the dataset case only.
- **B1**: B0 plus Xie et al. (NAACL 2025) static subquestions and their coverage, given as advisory evidence.

This dated archive contains B0/B1 comparisons. Final B2 comparisons are not included in this snapshot.

## Models

The model for the subquestions and the model for the classifier are always the same.

| Folder | Dataset | Classifier model | B1 subquestions |
|---|---|---|---|
| `B*/multi-turn/luna/` | mtRAG RAG_N | `openai/gpt-6-luna`, reasoning effort high | `B1_output/multi-turn/<RAG>_N/luna` (gpt-6-luna) |
| `B*/multi-turn/qwen/` | mtRAG RAG_N | `qwen/qwen3-32b` | `B1_output/multi-turn/<RAG>_N/qwen` (qwen3-32b) |
| `B*/single-turn/luna/` | Dragon Ball, 235 cases | `openai/gpt-5.6-luna` | gpt-5.6-luna |

Dragon Ball was not rerun with gpt-6-luna, because its B1 subquestions were made with gpt-5.6-luna. The `model` field in each file gives the classifier model.

## Files

| File | Content |
|---|---|
| `error_classification_<name>.json` | Full classifier output, one entry per case id |
| `comparison_<name>.json` | Predicted vs human labels per case (`correct`, `missed`, `extra`) |
| `metric/<name>.json` | Scores |

GitHub rejects files over 100 MB, so files that large are split by case into `_partXofN.json`. To load one:

```python
import glob, json
cases = {}
for path in sorted(glob.glob("results/Failure_output_new/B0/multi-turn/luna/error_classification_SelfRAG_N_part*.json")):
    cases.update(json.load(open(path, encoding="utf-8")))
```

## mtRAG scores

Labels E4-E16 are scored. Human labels are the 2-of-3 annotator agreement in `final_annotation_<RAG>_N`. The conversational turn Raptor C72#3 is removed, which leaves Raptor with 22 turns. Vector has 2 no-agreement turns, so 83 of its 85 turns are scored.

Each cell gives micro-F1 / macro-F1 over 13 labels.

| RAG | Turns | luna B0 | luna B1 | qwen B0 | qwen B1 |
|---|---|---|---|---|---|
| Raptor | 22 | 0.627 / 0.419 | 0.647 / 0.440 | 0.449 / 0.301 | 0.505 / 0.356 |
| HippoRag | 79 | 0.689 / 0.431 | 0.697 / 0.429 | 0.651 / 0.347 | 0.659 / 0.385 |
| Vector | 83 | 0.645 / 0.496 | 0.647 / 0.433 | 0.615 / 0.353 | 0.621 / 0.358 |
| SelfRAG | 98 | 0.608 / 0.372 | 0.614 / 0.416 | 0.670 / 0.345 | 0.668 / 0.338 |

qwen has higher precision (about 0.70-0.77) but lower recall than luna. It rarely gives E12, E13 or E14. Every B0/B1 difference is 1-4 labels, which is within run-to-run variation.

## Dragon Ball scores

Only the main predicted label is scored.

| | B0 | B1 |
|---|---|---|
| Accuracy | 0.570 (134/235) | 0.574 (135/235) |
| Micro-F1 | 0.580 | 0.586 |
| Macro-F1 (the 11 human labels) | 0.378 | 0.349 |

## Run notes

- E8 uses the v2 rule: if gold is retrieved in the top 20 but none of it reaches the generator's top 5, E8 is added. This rule was adopted after looking at the labels.
- The query rewrite is hidden from the classifier.
- For the qwen runs, every call went to one provider (SiliconFlow).
