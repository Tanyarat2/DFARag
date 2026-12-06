# Raptor failure data

`Raptor.json` contains 25 judge-incorrect turns from 25 conversations in `judge_run/runs/Raptor`. Turns must have saved decisions from PS, KH and WN in `Annotate_result/Raptor`; unanimous Not a failure / Excluded turns are omitted. Human annotation fields are not copied into records.

Answers, prior history, selected context, gold evidence and the original judge result are retained. Retrieved candidates, reranker scores and selected passages come from the exact matching native `dataset/multi-turn3/raptor.jsonl` record. No judge, retrieval or generation calls were made.

`manifest.json` records source hashes, selection counts, backup location and output hash.

Regenerate this snapshot with `python -B annotate_server/export_raptor_failure_data.py`.
