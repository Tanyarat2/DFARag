# Reviewed RAG failure data

This snapshot uses only RAG data and Annotate_result/<RAG>/annotations_<RAG>_<profile>.json. Every turn has an incorrect saved judge result and E1-E16 decisions from all three reviewers. Any excluded/no-failure/correct, missing, undecided or non-E outcome omits the turn. Human annotation identities, labels, notes, flags and evidence quotes are not included in records.

Records preserve conversation/task IDs, prior history, current question/answer, original generation history, selected context, native candidates and reranking metadata, gold answers/documents, and saved judge scores. The full matching dataset/multi-turn3 record is retained without truncation. No Conversation_, convos_ or C_ run or later retrieval experiment supplies these records. Unreviewed RAGs have counts in manifest.json but no empty dataset file.

Rebuild: `python3 -B annotate_server/manage.py build-failures --replace`
Validate: `python3 -B annotate_server/manage.py validate-failures`
