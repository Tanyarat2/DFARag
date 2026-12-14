# B2 r3 versus r6: agreement with human Gold

Same 15 aligned cases, excluding case 15; E4–E16; final MESEC labels. TP = matched Gold, FP = extra prediction, FN = missed Gold. Historical predictions and Gold are unchanged.

| Code | r3 TP/FP/FN | r3 F1 | r6 TP/FP/FN | r6 F1 |
|---|---:|---:|---:|---:|
| E4 | 6/0/0 | 100.00% | 6/0/0 | 100.00% |
| E5 | 1/6/0 | 25.00% | 0/8/1 | 0.00% |
| E6 | 1/0/2 | 50.00% | 0/0/3 | 0.00% |
| E7 | 3/1/1 | 75.00% | 3/1/1 | 75.00% |
| E8 | 2/1/3 | 50.00% | 2/1/3 | 50.00% |
| E9 | 0/0/0 | — | 0/0/0 | — |
| E10 | 4/0/1 | 88.89% | 2/2/3 | 44.44% |
| E11 | 0/0/0 | — | 0/0/0 | — |
| E12 | 2/2/2 | 50.00% | 3/3/1 | 60.00% |
| E13 | 4/6/1 | 53.33% | 4/5/1 | 57.14% |
| E14 | 2/0/5 | 44.44% | 0/0/7 | 0.00% |
| E15 | 2/0/0 | 100.00% | 1/0/1 | 66.67% |
| E16 | 0/1/0 | 0.00% | 0/0/0 | — |
| **Micro total** | **27/17/15** | **62.79%** | **21/20/21** | **50.60%** |

A dash means no Gold-positive or predicted examples for that code. E1–E3 are outside this comparison.

## E12 case-level agreement

| Run | True positives | False positives | False negatives |
|---|---|---|---|
| r3 | 6, 10 | 4, 14 | 7, 8 |
| r6 | 6, 7, 10 | 2, 4, 14 | 8 |

Gold has E12 in cases 6, 7, 8 and 10. r6 adds one TP (case 7) and one FP (case 2); E12 F1 rises from 50% to 60%.

## Interpretation

- The overall r3 advantage comes from higher TP counts for E5, E6, E10, E14 and E15, despite lower E12 recall. E4/E7/E8 predictions are identical across the two runs.
- Gold agreement does not independently validate an explanation. Both runs label case 14 E12 using omitted farewell-episode details, although the user asked about the end of the series; both are false positives against Gold.
- Both match Gold E12 in case 6, but the rationale uses water-ice availability while the request concerns hydrogen for combination with oxygen. Relevance of the omitted fact still needs review.
- r6 matches Gold E12 in case 7 by treating missing permit-age information as omission; r3 treats the supplied wrong age as an incorrect answer. This reveals a policy boundary, rather than proving the new rationale is superior.
- Both miss Gold E12 in case 8 because the MESEC finalizer calls the answer 1862 wholly off-topic, rather than an omission in an otherwise relevant answer.
- r6 loses E10 hits in cases 3 and 4; both also have answer-claim validation errors. These results do not isolate QG quality from classifier execution quality.

The archived r3 F1 of 40.58% uses a different label selection; the comparable final-label score is 62.79%.
