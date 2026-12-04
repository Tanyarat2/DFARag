# Conversation Raptor failure data

`Raptor.json` contains 20 turns from 20 conversations in `Conversation_Raptor`, using the same record schema as `Bin/Failure_data/Raptor.json`.

Every exported turn has a saved incorrect judge result and E1–E16 labels from all three annotators (PS, KH and WN). Excluded, Not a failure and undecided turns are omitted. Annotation identities, labels, notes and flags are not included in the records.

Answers, history, selected context, gold evidence, saved judge results and matched retrieval/reranking records are preserved. Generated turns use `dataset/multi-turn2/Raptor.jsonl`; imported original turns use their exact archived generation context. Retrieve and selected context remain separate. History ends at the exported turn; no later messages are included.

`manifest.json` records source/output hashes, counts and skipped annotated turns. No judge, retrieval or generation calls were made. `Bin` and all sources were read without modification.

To make another snapshot, use a new output folder:

```powershell
python -B annotate_server/export_conversation_raptor_failures.py --output Failure_data_new
```
