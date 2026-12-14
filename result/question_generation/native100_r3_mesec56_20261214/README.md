# Native100 r3: corrected MESEC preparation and GPT-5.6

Complete: 100/100 B2 classifications, using 12 workers. No new question-generation
or native RAG calls. Original interviews, answers and evidence are unchanged.

Changes: standard MESEC metadata preparation with the exact dataset reference
used by baseline B0, canonical MESEC ID mapping, and `openai/gpt-5.6-luna` for
classification. MESEC definitions, engine and finalizer are unchanged.

## Open locally

Run `START_NATIVE100.bat`, or run from the repository root:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native100_r3_mesec56_20261214 --runs-dir result/question_generation --port 8773 --open-browser
```

The viewer reads saved results without an API key or GPU inference. The previous
`native100_r3_20261214` run and historical native16 runs remain in the menu.

## Scores

Same 98 common cases; the two missing main baselines remain excluded:

| Condition | Micro F1 |
| --- | ---: |
| B0 main | 64.49% |
| B1 main | 62.79% |
| Previous B2 | 55.45% |
| Corrected B2 | 62.96% |

Both preparation and classifier model changed, so the score difference does not
separate their individual effects. This does not establish a gain from changing QG.
Published macro-F1 excludes labels absent from both gold and predictions and can
use different denominators across conditions. Supplemental macro on the same ten
gold-positive labels: B0 57.40%, B1 55.52%, corrected B2 56.89%.

## Validation and uncertainty

All 100 dataset source proofs verify, and 99 metadata enums are supported.
RAPTOR C72 T3 keeps the source value `CONVERSATIONAL`; one other case has a
metadata/reference conflict. Existing MESEC policy leaves those uncertain.
E9 assessments: 69 no-failure, 15 failure, 16 unknown (including partial cases).
Gold E9 true positives improved from 3 to 17; E14 from 1 to 6.

Thirty classifications retain technical flags in some checks. The original 82
follow-up-verifier `needs_review` probes across 58 cases are preserved. Saved
classifications do not certify every semantic judgment or quote check.

See `metadata_preflight.json`, `canary_verification.json`,
`final_verification.json`, `identity_mapping.json`, and
`comparison_previous_b2.json` for the audit.
