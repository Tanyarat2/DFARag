# Reviewed RAG_N failure turns

One JSONL record per selected conversation and method. Conversations are omitted when every judge-incorrect turn was dismissed. Selected turns have E1-E16 failure labels from at least two distinct reviewers. The earliest qualifying turn is kept.

| Run | Verified turns |
| --- | ---: |
| Raptor_N | 23 |
| HippoRag_N | 79 |
| Vector_N | 85 |
| SelfRAG_N | 98 |

The question is the original user question. The rewritten_query field copies the retrieval_query field from the exact matching turn in dataset/multi-turn-n.

The export preserves the answer, conversation through the selected turn, generation history, gold evidence, selected and retrieved passages, reranking and generation traces, and the saved judge evaluation. The manifest records source checksums, comparisons against the data used by Annotate, and spot checks against the running Overview server.

This export was verified against the local annotation snapshots listed in the manifest. Reproducing the audit requires those exact versions of the source files. Some local reviewer decisions were newer than the Git versions at export time.
