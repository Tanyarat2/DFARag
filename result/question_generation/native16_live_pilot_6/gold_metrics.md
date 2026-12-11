# B0/B2 precision, recall and F1 against Gold

Micro-averaged multilabel scores over E1–E16. Gold uses at least two votes and a strict majority of distinct human reviewers; all selected cases have three reviewers.

| Scope | Method | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 aligned cases | B0 | 32.00% | 19.05% | 23.88% | 8 | 17 | 34 |
| 15 aligned cases | B2 | 44.44% | 28.57% | 34.78% | 12 | 15 | 30 |
| 16 cases (provisional) | B0 | 30.77% | 17.78% | 22.54% | 8 | 18 | 37 |
| 16 cases (provisional) | B2 | 43.33% | 28.89% | 34.67% | 13 | 17 | 32 |

SelfRAG C01 T3 is excluded from the primary 15-case comparison because its frozen answer/context differs from the current RAG_N export and annotations contain no answer hashes. The all-16 result is a sensitivity analysis, not a verified alignment claim.

Unresolved labels are not positive predictions and count as false negatives when present in Gold. No cases are excluded merely for uncertain classification. Exact label-set matches: 0 for either method in either scope.

`gold_metrics.json` contains the complete per-case label sets, per-label counts, annotation fingerprints and scoring policy. Results were cross-checked against the project’s `paired_summary` evaluator.
