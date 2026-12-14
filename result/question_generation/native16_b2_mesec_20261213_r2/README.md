# Native16 V3: paired B1/B2 diagnostics

Status: incomplete

B1 precommits all questions before probe answers; B2 adapts to verified previous observations. Both use six workers, at most six answered probes, shared native backends, semantic evidence rules and budget ceilings. E1/E3/E11 excluded. E8 is not assigned from reference-document counts. Scores compare the same completed aligned pairs. Historical B0 and all V2 results are preserved.

Run `START_NATIVE16.bat`, or from the repository root:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_b2_mesec_20261213_r2 --runs-dir result/question_generation --port 8773 --open-browser
```

Open http://127.0.0.1:8773/ and select the experiment from Question run. All Native16 versions share this one viewer. Start only one server.
