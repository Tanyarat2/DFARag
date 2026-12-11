# Native16 corpus B2 rerun

This run contains fresh B2 interviews with a corrected six-question budget and corpus-verified document identities. The original B0 predictions and human majority Gold are reused unchanged. The previous native16 run is retained separately and is available in the viewer's run selector.

From the repository root on Windows:

```powershell
git pull --ff-only origin Questin_generation_ps
.\START_NATIVE16_CORPUS_B2.bat
```

`START_NATIVE16_B0_B2.bat` also opens this new run. The browser opens automatically on an available local port. The viewer reads saved files; it needs no API key, GPU, model download or additional Python packages.

Command-line alternative:

```powershell
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_corpus_rerun_20261211_2305 --runs-dir result/question_generation --port 0 --open-browser
```

The purple badges show Gold. Each case displays the original question/answer, saved follow-ups and their passages, B0 and B2 failure labels, and classification evidence. The score table shows micro precision, recall and F1 over aligned completed pairs. `gold_metrics.json` and `completion.json` record the actual coverage; an incomplete snapshot is labelled partial rather than counted as a complete experiment.

The primary evaluation retains the existing exclusion of SelfRAG C01 T3 because its frozen answer/context variant is not verified against the annotation version. All16 results remain visible. Unknown Gold-positive labels count as false negatives.

E4/E7/E8 document thresholds are unchanged. Unverified RAPTOR summary identity remains unknown. E4's reference citations use independently verified corpus reference passages in the evaluator role, not as material retroactively supplied to the generator. This is a combined B2 update against a fixed historical B0, not an isolated question-only ablation.

`publication_manifest.json` records source fingerprints. `runtime_changes.patch`, `run_metadata.json`, `corpus_evidence_summary.json` and `runtime_recovery.json` document the experiment and the repaired offline tokenizer cache. Large caches, model files, raw request audits and GPU logs remain on the compute server.
