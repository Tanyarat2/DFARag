# Native RAG: Gold, B0 and B2 interviews

This saved run contains 16 completed native-RAG cases, 35 follow-up Q&A pairs,
and 32 classifications: B0 and B2 for every case. The classifier is
`failure_classification.errorclassification.pipeline.classifier.FailureClassifier`,
using `openai/gpt-6-luna`, four total workers and at most two semantic passes.
B0 sees original evidence; B2 additionally sees the saved follow-up observations.
Some findings remain unresolved. Separate follow-up answer-verifier outputs
were not produced and are not invented by the viewer.

## Open after pulling the repository

From the repository root:

```sh
python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_live_pilot_6 --port 8773 --open-browser
```

On Windows, double-click `START_NATIVE16_B0_B2.bat` in the repository root to
choose an available local port and open the browser automatically. Keep the
terminal open; Ctrl+C stops it. After future Git pulls, restart this server.
Viewing saved results needs Python's standard library and makes no API/GPU calls.

Gold appears in purple, beside B0/B2 and in the comparison panel. It is read
from the repository's `Annotate_result/<source_method>/annotations_*.json`, using
at least two votes and a strict majority of distinct matching reviewers.
Both list exports and wrapped annotation dictionaries are supported. Human
labels are display/evaluation references and were not classifier inputs.

Annotations match method/conversation/turn and contain no frozen answer hashes.
SelfRAG C01 T3 preserves an earlier answer/context variant than the current
RAG_N export; its Gold alignment note must be checked before accuracy claims.

This publication includes only the inputs/selection, immutable interview
records and classification predictions required for review. Stage logs,
request caches, raw API audits and model assets stay in the compute workspace.
