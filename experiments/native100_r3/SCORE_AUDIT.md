# Native100 r3 score audit

Offline inspection of the saved 100-case run. No questions, predictions, human
labels, MESEC rules, or published scores were changed. No new API calls were made.

## Observed result

The 98 common original-turn cases have these final-label micro scores:

| Condition | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 138 | 90 | 62 | 60.53% | 69.00% | 64.49% |
| B1 | 135 | 95 | 65 | 58.70% | 67.50% | 62.79% |
| B2 | 117 | 105 | 83 | 52.70% | 58.50% | 55.45% |

B2 is 9.04 percentage points below B0 and 7.34 below B1. The comparison is
not evidence of an improvement, and it does not isolate the effect of adaptivity.

## Confirmed evaluator input defect

All 98 scored B2 predictions have `e9_assessment.status = unknown`, with the
reason `A valid gold-answer E9 assessment is unavailable.` This is distinct from
the 82 follow-up probes carrying citation-verifier `needs_review` flags.

The saved B2 case 003 `answerability_assessment` explicitly records:

```json
{
  "status": "needs_review",
  "answerability_basis": {
    "original_metadata": "UNANSWERABLE",
    "metadata_provenance": null,
    "metadata_status": "unverified",
    "answerability": "unknown",
    "reason": "Missing or mismatched current-task answerability provenance; unfamiliar mtRAG gold wording is not assumed answerable."
  }
}
```

The native100 B2 adapter calls `build_mtrag_case_input(row_copy)` directly and
does not attach verified answerability source metadata. The standard MESEC loader
calls `attach_metadata(cases, answerability_tasks)` when `answerability_tasks` is
provided. Rebuilding the 100 saved original rows and applying the unchanged
`verify_metadata` check reproduces:

- 99 cases: missing or mismatched current-task answerability provenance.
- 1 case, RAPTOR C72 T3: recorded value `CONVERSATIONAL`, outside the metadata
  verifier's accepted enum. This requires checking the existing dataset policy,
  not inventing a replacement value to improve a score.

The expected reference-task source was not found at
`dataset/mtrag_reference/generation_tasks/reference.jsonl` in either the main
workspace or the native100 source worktree. A verified source must be located
before repairing evaluator preparation. A recorded `UNANSWERABLE` string alone
does not meet the unchanged provenance requirement.

This input belongs to MESEC's existing evaluator policy. It is not human
failure-code gold and must not be fed into the QG/interview planner.

Relevant frozen code:

- [B2 direct classifier construction](../../outputs/question_generation/native100_r3_20261214/.runtime/Question_generation/B2/run_mesec_matched.py)
- [Standard loader and metadata attachment](../../outputs/question_generation/native100_r3_20261214/.runtime/error_classification/evidence_staged_method/data/multiturn.py)
- [Metadata verification](../../outputs/question_generation/native100_r3_20261214/.runtime/error_classification/evidence_staged_method/answerability/metadata.py)
- [E9 derivation](../../outputs/question_generation/native100_r3_20261214/.runtime/error_classification/evidence_staged_method/answerability/assessor.py)
- [Saved case 003 assessment](../../outputs/question_generation/native100_r3_20261214/arms/b2/cases/case_003/classification_result.json)

## Which labels account for the decline?

| Code | B0 TP / FP / FN | B2 TP / FP / FN | Observation |
| --- | --- | --- | --- |
| E9 | 19 / 1 / 2 | 3 / 0 / 18 | Sixteen B0 true positives are missing from B2; all scored B2 computed E9 assessments are unavailable |
| E5 | 5 / 12 / 11 | 5 / 22 / 11 | Ten additional false positives |
| E6 | 1 / 5 / 3 | 2 / 8 / 2 | One additional true positive and three additional false positives |
| E10 | 15 / 14 / 1 | 11 / 15 / 5 | Four fewer true positives |
| E12 | 17 / 23 / 4 | 17 / 23 / 4 | No aggregate improvement |
| E13 | 11 / 21 / 3 | 10 / 26 / 4 | One fewer true positive and five additional false positives |
| E14 | 2 / 4 / 26 | 1 / 2 / 27 | Twenty-seven of 28 gold positives are missed |

E4, E7 and E8 also have identical aggregate TP/FP/FN across B0 and B2. Equal
aggregate counts do not establish identical reasoning or case-by-case behavior.

## By retrieval method

| Method | Common cases | B0 F1 | B1 F1 | B2 F1 |
| --- | ---: | ---: | ---: | ---: |
| RAPTOR | 23 | 69.23% | 65.62% | 50.85% |
| HippoRAG | 25 | 71.58% | 70.21% | 70.59% |
| Vector | 25 | 59.18% | 58.59% | 57.43% |
| SelfRAG | 25 | 57.14% | 56.88% | 47.46% |

RAPTOR and SelfRAG account for the largest observed method-level declines.
These numbers do not identify whether fresh retrieval, QG, evidence verification,
or classifier behavior caused an individual change.

## Verifier warnings and model mismatch

Across the common 98 cases, B2 is worse in both groups:

| Group | Cases | B0 F1 | B2 F1 |
| --- | ---: | ---: | ---: |
| At least one follow-up verifier `needs_review` | 56 | 63.24% | 54.18% |
| No such flag | 42 | 66.29% | 57.31% |

Thus removing citation-review cases is not a demonstrated explanation or remedy.
These observational groups are not controlled experiments.

All 98 B0 results record `openai/gpt-5.6-luna`; all 98 B2 results record
`openai/gpt-6-luna`. Matching MESEC source code did not match every evaluator
input or model setting.

## Next valid comparison

1. Locate and verify the original dataset answerability task source; resolve
   enum handling using the existing policy.
2. Repair evaluator preparation in a separate, versioned run. Preserve this run
   and the saved QG questions/answers unchanged.
3. Reclassify the frozen observations with a consistent evaluator model and
   metadata policy across conditions. Do not copy B0 E9 labels into B2 or select
   per-case labels using human gold.
4. Audit the remaining E5/E13 false positives and E10/E14 misses after the
   preparation issue is resolved. Fixing E9 preparation does not guarantee that
   B2 outperforms either baseline.

The present score remains the score of the published run. It should not be
described as a clean, matched test of adaptive QG.

## Follow-up: classification-only correction

After the user authorized a corrected GPT-5.6 run, the original reference source
was found on disk in the mt-rag-benchmark `mtrag-human/generation_tasks` export.
Its SHA-256 is exactly the historical B0 source hash:
`b3dde4076f9f692a99513e424a0a39f57591dbe45600a4c1017aaa7a7edcfaac`.

The separate run `native100_r3_mesec56_20261214` uses the unchanged saved
interviews, the standard metadata-aware MESEC loader and `openai/gpt-5.6-luna`.
It maps 75 `_N` query aliases to canonical MESEC IDs for provenance checks,
without changing questions, answers, histories or passages. All 100 source proofs
verify; 99 metadata enums are supported. The existing CONVERSATIONAL exception
and one metadata/reference conflict remain subject to the original MESEC policy.

Five metadata-category canaries passed, including a valid computed E9 failure
for the UNANSWERABLE canary. The two changes are evaluator preparation and model;
their individual causal contributions cannot be inferred from this one rerun.

The corrected run completed all 100 classifications. On the same 98 common
cases, B2 micro-F1 increased from 55.45% to 62.96% (B0 64.49%, B1 62.79%).
Gold E9 true positives increased from 3 to 17; E14 true positives from 1 to 6.
Thirty new classifications retain technical flags in some checks, versus 29 in
the prior 100-case B2 run. The 82 follow-up-verifier review flags are unchanged.

The published macro-F1 denominator excludes labels absent from both gold and
predictions, so it differs across these conditions. As a supplemental diagnostic
on the same ten gold-positive labels, macro-F1 is B0 57.40%, B1 55.52%, and new
B2 56.89%. The primary published scores and original predictions remain unchanged.
