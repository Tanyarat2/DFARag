# Reviewed RAG failure data

Each JSONL line is one reviewed, judge-incorrect RAG turn with its original evidence.

| Method | Turns | Conversations | Selection |
| --- | ---: | ---: | --- |
| Raptor | 25 | 25 | Existing snapshot |
| HippoRag | 80 | 80 | At least two failure-labelled annotators; earliest qualifying turn per conversation |
| Vector | 96 | 96 | At least two failure-labelled annotators; earliest qualifying turn per conversation |

For HippoRag and Vector, at least two distinct annotators must assign E1-E16
failure labels. They need not choose the same E-code. The third may mark
Not a failure / Exclude or have no saved decision. Select the earliest qualifying
judge-incorrect turn per conversation. All omitted turns and missing third
decisions are listed in each method's export report, referenced by manifest.json.

Records preserve history questions/answers, original question and answer, IDs and
C numbers, gold answers/reference passages, saved judge scores, 20 native retrieval
candidates, 5 selected contexts, and recorded retrieval/reranking/generation traces.
`rewritten_query` is copied exactly from the matching `retrieval_query` in
`dataset/multi-turn3/<backend>.jsonl`; the original `question` is preserved.
Gold passages may be empty where the reference provides none; full_document may
be null. Human annotation labels, identities, notes and evidence quotes are not
included in the data records. No answers, queries or judge results are regenerated.

Per-method source snapshots, hashes, selection policies and output hashes are in
manifest.json. Earlier files are backed up under outputs/failure_data_backups/.
