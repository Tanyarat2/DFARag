# B0 failure classification results

B0 is the baseline: the ESEC classifier sees only the original case, with no added follow-up questions. Model: `openai/gpt-5.6-luna`.

| Folder | Dataset | Labels per case |
|---|---|---|
| `single-turn/` | Dragon Ball, 235 cases | one human label |
| `multi-turn/` | mtRAG `Failure_data/RAG_N`: Raptor, HippoRag, Vector, SelfRAG | several (at least 2 of 3 annotators agree) |

## Files

- `error_classification_<name>.json`: full classifier output, one entry per case id. Dragon Ball is split into 5 parts (47 cases each) because GitHub rejects files over 100 MB.
- `comparison_<name>.json`: predicted vs human labels per case (`correct`, `missed`, `extra`)
- `metric/<name>.json`: scores

To load all Dragon Ball cases:

```python
import glob, json
cases = {}
for path in sorted(glob.glob("Failure_output/B0/single-turn/error_classification_DragonBall_part*.json")):
    cases.update(json.load(open(path, encoding="utf-8")))
```

## Scores

Dragon Ball (the main predicted label is scored): 134 of 235 correct, accuracy 0.570, macro-F1 0.341. The human label is somewhere in the predicted list for 156 of 235.

mtRAG (labels E4-E16):

| RAG | Turns scored | Micro-P | Micro-R | Micro-F1 | Macro-F1 |
|---|---|---|---|---|---|
| Raptor | 23 | 0.662 | 0.726 | 0.692 | 0.449 |
| HippoRag | 79 | 0.605 | 0.731 | 0.662 | 0.393 |
| Vector | 83 of 85 | 0.584 | 0.667 | 0.622 | 0.426 |
| SelfRAG | 98 | 0.542 | 0.567 | 0.555 | 0.352 |

- Two Vector turns have no agreed human label and are not scored.
- The two datasets are scored differently, so their numbers cannot be compared.
- Repeating a run changes the scores. A second Raptor B0 run, with the settings used for the B1 and B2 runs, gave micro-F1 0.641 and macro-F1 0.419. Use that run, not the one in this folder, when comparing B0 with B1 or B2 on Raptor.
- Some final classifier rules were chosen after looking at human labels for part of the mtRAG data, so these are development results, not an unseen test.
- `source_file` and `run` fields name folders in the local project, which are not in this repository.
