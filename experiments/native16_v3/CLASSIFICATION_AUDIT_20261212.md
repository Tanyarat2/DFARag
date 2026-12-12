# V3 classification audit — 12 December 2026

The saved V3.2 results do not demonstrate a meaningful B2 improvement over B1.
On the same 14 completed, aligned cases:

| Condition | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 14 | 14 | 27 | 50.00% | 34.15% | 40.58% |
| B2 | 14 | 13 | 27 | 51.85% | 34.15% | 41.18% |

B2 gains three Gold-positive labels that B1 misses (case 3 E13, case 12 E7,
case 14 E15), but loses three that B1 detects (case 2 E10, case 8 E10,
case 13 E14). Recall is unchanged. One fewer false positive accounts for the
0.60 percentage-point F1 increase. B1 case 6 is unfinished and case 15 has
unverified original-answer alignment; neither contributes to this comparison.

## Concrete failures

1. **Original/follow-up source confusion, case 2 (Raptor_N C11 T1, B2).**
   The E10 proposal quotes health insurance, paid time off and childcare as
   original-answer claims. None appears in the original answer. All three appear
   in both saved follow-up responses. The exact-source validator correctly rejects
   these quotes. Restoring this proposed E10 mechanically would validate a
   diagnosis of the wrong answer. The independent classification needs correction.

2. **Real quote altered in presentation, the same case's E13 proposal.**
   The original contains `Encourages Collaboration**: Reduces jealousy and competition.`
   The classifier omits the Markdown markers in its quote. That quote also fails
   exact validation. The model should copy the actual source span; source matching
   should not be relaxed to permit invented or approximate evidence.

3. **Invalid proposals bypassed the correction loop.**
   `validate_prediction` conservatively downgrades an invalid supported proposal
   to `unknown`, but does not raise an error. Consequently `Model.ask` treats the
   response as validated, does not invoke its existing correction attempt, and the
   run writes a completed classification. In the saved results, 9 B1 proposals
   and 6 B2 proposals were downgraded for failed prerequisites. Some prerequisites
   reflect genuinely unavailable original evidence, so they must remain unknown.

4. **More probes cannot supply missing original provenance.**
   Both conditions miss all six aligned Gold-positive E4 labels. The original
   index availability required by this protocol is not established by a new
   follow-up search. Both also miss all five aligned Gold-positive E8 labels.
   E8's declared semantic prerequisites and their agreement with the annotation
   policy need examination; changing thresholds using these Gold labels would
   confound the evaluation.

## Implemented correction and limits

The classification entry point now rejects supported proposals that fail evidence
validation, feeding their exact errors into the bounded model correction loop.
The prompt explicitly separates original-answer claims from fresh responses and
requires literal original quotes including Markdown. B1 and B2 use the same
validation policy, two-pass classifier and maximum four classification requests.
Repeated invalid responses remain failed jobs instead of successful empty output.
Genuine unknowns and valid empty predictions remain permitted.

`reclassify_saved.py` reconstructs the validation inputs from each saved source
catalog and requires exact catalog equality. It does not run native probes, read
human Gold, or overwrite the historical snapshot. Offline preflight accepts 31
saved jobs; the missing B1 case 6 still requires native HippoRAG execution.

No new inference or score improvement is claimed in this audit. Corrected
predictions must be generated with the configured API model and evaluated on the
same cases before deciding whether B2 improves.
