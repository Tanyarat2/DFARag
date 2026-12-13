# Native16 B2 + MESEC completed results

Completed 16/16 B2 cases with six workers and OpenRouter `openai/gpt-6-luna`.
B0 MESEC and B1 Xie questions/coverage plus MESEC predictions were imported from
main (`32dad68`), with no B0/B1 inference rerun. Their configured model was
`openai/gpt-5.6-luna`; B2 uses the same locked MESEC engine and finalizer with a
different model. Core engine identity: `76f58c4d28073939`.

Scores use the same 15 aligned cases (case 15 excluded), E4–E16:

| Condition | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| B0 main | 55.00% | 52.38% | 53.66% | 46.59% |
| B1 Xie + MESEC main | 60.00% | 57.14% | 58.54% | 54.65% |
| B2 | 61.36% | 64.29% | 62.79% | 57.88% |

B2 permits an initial stop only with exact selected-passage citations covering
all user requirements. MESEC then independently assesses original records,
without supplementary observations or automatically accepting the stop rationale.
Frozen interview execution alignment is recorded for history/answer variants.

From the repository root, start the existing viewer:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_b2_mesec_20261213_r3 --runs-dir result/question_generation --port 8773 --open-browser
```

Open http://127.0.0.1:8773/. Stop an older viewer on that port before starting.
No API key or GPU is needed to view these saved results. Private caches, model
assets and worker logs are excluded from this export.
