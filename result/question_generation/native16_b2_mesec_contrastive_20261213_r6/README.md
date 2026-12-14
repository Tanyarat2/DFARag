# B2 contrastive QG + frozen MESEC: native16_b2_mesec_contrastive_20261213_r6

Status: complete. Six workers; only B2 inference was run. B0/B1 classifications and B1 Xie questions were imported unchanged.

Scores in `aligned_scores.json`, `gold_metrics.json`, and the viewer use final MESEC labels on the same 15 aligned cases (E4–E16; case 15 excluded). Historical B0/B1 model settings differ from B2; these 16 cases were used during development. Classification completion does not establish validation completeness or successful primary-cause attribution.

From the repository root:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_b2_mesec_contrastive_20261213_r6 --runs-dir result/question_generation --port 8773 --open-browser
```

Choose B0/B1/B2 in the viewer. No API key or GPU is needed for review.
