# Reviewed RAG failure data

This Raptor snapshot contains 25 judge-incorrect turns from the latest RAG run and its saved annotator results. Each retained turn has saved decisions from PS, KH and WN, and at least one reviewer assigned an E1-E16 failure label. A turn is omitted as not a failure only when all three reviewers dismiss it; incomplete three-reviewer turns are omitted. Human annotation labels, identities, notes and evidence are not included in the records.

Records retain conversation IDs and C numbers, full prior history, question and answer, gold answers and documents, judge scores, and the matching native multi-turn3 RAG generation and retrieval data. Each record includes 20 retrieved candidates and 5 selected/reranked passages. No answers or judge results are regenerated. Source file hashes and per-record provenance are in manifest.json.

Rebuild: `python3 -B annotate_server/manage.py build-failures --replace`
