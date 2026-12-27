# Dynamic probing for RAG failure attribution

Prepare recorded RAG conversations, judge answers, annotate failures, and run
failure classification with optional probing evidence. Start with the
[User Guide](USER_GUIDE.md) for setup, commands and troubleshooting.

After installing dependencies, use the root launcher.

    python run.py doctor
    python run.py annotate

Validate classification without inference with python run.py classify --dry-run.
Use python run.py --help to list all workflows.

| Folder | Purpose |
| --- | --- |
| dataset | Recorded DragonBall and mtRAG traces |
| corpora | Passage corpus setup and provenance |
| judge_run | Preparation, judging, saved runs and live annotations |
| annotate_server | Annotation UI, agreement and export tools |
| Annotate_result | Exported independent reviewer decisions |
| Failure_data | Selected failure cases with matching evidence |
| failure_classification | Current classifier, question generation and RAG adapters |
| error_classification | Earlier ESEC/RAGEC implementations for saved comparisons |
| conf | Required earlier-classifier CLI settings |
| results | Saved static-question and classification experiments |

The earlier classifier keeps its import paths and checksum lock because recorded
comparisons depend on that implementation. The current package uses a different
answerability procedure and should be evaluated as its own version.

Generated ChatGPT outputs, previews and stale package metadata have been removed.
New maintenance backups and cloud packages use ignored runtime/.
