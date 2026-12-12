# Raptor r3 (MESEC, B0) — 2026-12-08

Run: `result/error_classification/ESEC_mtrag_raptor/` (labels: `predictions_by_query.json` → `final_detection.failures`). Cost $0.749 of $1.2.
No human labels yet, so nothing is scored.

| Turn | r3 labels | r2 labels |
|---|---|---|
| 1c7481#1 | E13 | E6 E10 E13 |
| 258193#5 | E10 E13 | E10 E13 |
| 2b34f5#2 | E6 E14 (tech error: E9 check) | E9 E10 E13 |
| 2f94b6#4 | E9 E13 (tech error: resolver) | E9 E10 |
| 4751cd#1 | E7 E10 | E7 E8 E10 E13 |
| 4a8369#4 | E6 E10 E13 | E5 E6 E10 E13 |
| 4da5a7#4 | E9 | E9 |
| 4fb995#3 | E6 E13 E14 | E5 E6 E13 E14 |
| 535ebd#2 | E9 E10 (tech error: generation claims) | E10 |
| 61374b#2 | E5 E10 E13 | E5 E6 E10 |
| 6af533#1 | E9 E13 | E9 E13 |
| 7cb06b#4 | E7 E10 | E7 E8 E10 E13 |
| 8040cc#4 | E9 E13 | E9 E10 E13 |
| 94d04f#2 | E13 (tech errors: fact map, trace, generation) | E13 |
| 9c5293#5 | E6 E13 | E5 E6 E10 E13 E16 |
| af5e45#1 | E9 E13 | E9 |
| ca6f01#2 | E10 (tech error: generation claims) | E10 |
| dc1aaa#1 | E7 E13 | E7 E8 |
| e0f8a5#2 | E10 | E10 |
| f0d308#3 | E9 | E9 E13 |

- Turns with technical validation errors: 10 → 5.
- E8: 3 → 0 (the E7+E8 turns are now E7 only, as designed).
- E5+E6 together: 4 turns → 0. E6 alone: 4 turns.
- The 3 "clear E6" turns: 4fb995#3 E6 (kept); 61374b#2 E5 (was E5+E6); e0f8a5#2 no E5/E6. With the rewrite hidden, the classifier
  cannot see that the retrieval query drifted to an earlier turn, so rewrite-caused E6 is not always found (expected; left for B2).
- Salary turn 1c7481#1: no E5/E6 now (E13 only).
- Label counts r3: E13 12, E10 8, E9 7, E6 4, E7 3, E14 2, E5 1.

## Update 2026-12-08: E4 document rule (mtRAG annotation rule)

E4 = initial retrieval found fewer than 50% of the gold documents (exactly 50% = no E4; no gold = no E4).
Decided in code after all model calls, so r3 was recomputed offline (no rerun): `result/error_classification/ESEC_mtrag_raptor/labels_with_e4_document_rule.json`.
E4 now on 9/20 turns (was 0): 1c7481#1, 4a8369#4, 4fb995#3, 61374b#2, 7cb06b#4, 94d04f#2, 9c5293#5, ca6f01#2, e0f8a5#2 (8 of them retrieved 0 gold docs).
The 8 turns without gold documents (unanswerable) never get E4.

## E12 check (2026-12-08, offline): no bug
- The coverage step ran on all 20 turns. Requirement behavior: answered 28, not_addressed 13, partial_with_limitation 3; omissions returned: 0.
- All 13 not_addressed facts were NOT in the generator input (missing 12, unknown 1), so E12 correctly does not apply (upstream loss; matches E4 on 9/20 turns).
- E12 shows "unknown" (not "no_failure") because the engine reports generation labels that were not found as unknown; same in single-turn (held-out: E12 unknown 174, failure 11, never no_failure).
- Extended E12 (unnecessary abstention) needs response_behavior=abstained; none occurred. One borderline turn: 1c7481#1 (salary), fact present in generator input, answer says "The evidence does not provide specific alternative salary models" (judged partial_with_limitation, not abstained). Worth a look when human labels arrive.
