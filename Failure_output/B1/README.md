# B1 failure classification results

B1 is the B0 classifier (ESEC) plus static subquestions in the style of Xie et al. (NAACL 2025). The subquestions and their coverage are added to the classifier's input as advisory evidence. Everything else is the same as in `../B0/`.

| | Model |
|---|---|
| Classifier (`model` in every file) | `openai/gpt-5.6-luna`, same as B0 |
| Subquestions and coverage, mtRAG (`question_model`) | `gpt-6-luna`, effort high (`B1_output/multi-turn/`) |
| Subquestions and coverage, Dragon Ball (`question_model`) | `openai/gpt-5.6-luna` (reported by the team; not recorded in the file itself) |

| Folder | Dataset | Labels per case |
|---|---|---|
| `single-turn/` | Dragon Ball, 235 cases | one human label |
| `multi-turn/` | mtRAG `Failure_data/RAG_N`: Raptor, HippoRag, Vector, SelfRAG | several (at least 2 of 3 annotators agree) |

## Files

- `error_classification_<name>.json`: full classifier output, one entry per case id. Dragon Ball is split into 5 parts (47 cases each, the same cases per part as B0) because GitHub rejects files over 100 MB.
- `comparison_<name>.json`: predicted vs human labels per case (`correct`, `missed`, `extra`)
- `metric/<name>.json`: scores

To load all Dragon Ball cases:

```python
import glob, json
cases = {}
for path in sorted(glob.glob("Failure_output/B1/single-turn/error_classification_DragonBall_part*.json")):
    cases.update(json.load(open(path, encoding="utf-8")))
```

## Scores

Dragon Ball (the main predicted label is scored): 135 of 235 correct, accuracy 0.574, macro-F1 0.286 (B0: 134 of 235, 0.570, 0.341). The human label is somewhere in the predicted list for 161 of 235 (B0: 156).

mtRAG (labels E4-E16):

| RAG | Turns scored | Micro-P | Micro-R | Micro-F1 | Macro-F1 | B0 Micro-F1 / Macro-F1 |
|---|---|---|---|---|---|---|
| Raptor | 23 | 0.636 | 0.677 | 0.656 | 0.427 | 0.641 / 0.419 (repeat run, see below) |
| HippoRag | 79 | 0.592 | 0.746 | 0.660 | 0.405 | 0.662 / 0.393 |
| Vector | 83 of 85 | 0.577 | 0.698 | 0.631 | 0.482 | 0.622 / 0.426 |
| SelfRAG | 98 | 0.539 | 0.572 | 0.555 | 0.413 | 0.555 / 0.352 |

All four RAGs together (283 turns): micro-F1 B1 0.614, B0 0.609; macro-F1 B1 0.475, B0 0.426.

- **B1 is not clearly better than B0.** Running B0 on Raptor twice changed micro-F1 by about 0.05 (0.692 and 0.641), which is larger than any B0-B1 difference here.
- For Raptor, compare B1 with the repeat B0 run (0.641 / 0.419), which used the same settings. The Raptor files in `../B0/` come from the other run (0.692 / 0.449).
- On later mtRAG turns the subquestions were written from the RAG's own rewritten query, not from the user's message. Some rewrites are wrong.
- Two Vector turns have no agreed human label and are not scored.
- The two datasets are scored differently, so their numbers cannot be compared.
- Some final classifier rules were chosen after looking at human labels for part of the mtRAG data, so these are development results, not an unseen test.
- `source_file` and `run` fields name folders in the local project, which are not in this repository.
