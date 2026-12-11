# Native16 V2 results

Status: **incomplete**. See `experiment_progress.json` and `gold_metrics.json` for coverage.

Minimum one reviewed, answered probe; maximum six. Four workers share an exclusive GPU queue. B0 and human Gold are frozen from V1. Partial scores cover completed pairs only; the main comparison excludes the existing case 15 answer-variant mismatch.

Open from the repository root:

```bash
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_v2_min1_20261212 --runs-dir result/question_generation --port 8773
```

Then visit http://127.0.0.1:8773/ . On Windows, use `START_NATIVE16_V2.bat`.

The snapshot excludes API caches, secrets, logs and model assets. The full experiment and paid caches remain on the experiment server.
