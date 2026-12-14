# R3 large-run B0/B1/B2 comparison

Status complete. B2 100/100: RAPTOR 25, HippoRAG 25, Vector 25, SelfRAG 25.
The run used frozen r3 question-generation code, MESEC, and twelve case workers.

B0 and B1 failure labels come from pinned main. Original method, conversation, turn, question and answer are checked. Raptor C31 T5 and C44 T2 have no historical main B0/B1 and remain visible with missing baselines. Paired scores use only common completed cases. Historical baseline model settings differ from B2.

Open http://127.0.0.1:8773/?run=native100_r3_20261214&case=1&arm=b2

## Open locally

On Windows, run `START_NATIVE100.bat` from the repository root.
Alternatively, run this command from the repository root:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native100_r3_20261214 --runs-dir result/question_generation --port 8773 --open-browser
```

This viewer reads saved results. No API key, GPU inference, or new experiment run is required.
If port 8773 is occupied, close the previous viewer or choose another `--port`.

## Completion and verification

All 100 final MESEC results are saved. Follow-up verifier checks retain
`needs_review` for 82 of 181 probes across 58 cases; these checks remain visible
and were not silently marked as passing. Completion does not certify every
follow-up citation or semantic judgment.

Three failed intents were recovered by restoring protected-term letter casing
from the original dialogue; the remaining RAPTOR interview was resumed through
the existing planner/reviewer. The original cumulative request budgets remained
in force. Checksums confirm that the 96 previously completed cases' diagnostic,
classification, and condition-packet artifacts were preserved.

See `technical_recovery_plan.json`, `technical_recovery_verification.json`, and
`final_verification.json` for the recovery and integrity checks.

## Paired results

Scores use the 98 cases with both historical main baselines available:

| Condition | Micro F1 |
| --- | ---: |
| B0 | 64.49% |
| B1 | 62.79% |
| B2 r3 | 55.45% |

These compare complete experimental conditions with different model settings;
they do not isolate the effect of adaptive questioning.
