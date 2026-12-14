# Local question-generation runs

Start `START_NATIVE100.bat` or run the viewer with
`--runs-dir result/question_generation`. The Question run menu discovers saved
experiments in both `result/question_generation` and `outputs/question_generation`.
When both contain a run with the same name, the explicitly selected runs directory
takes precedence.

`START_NATIVE100.bat` now opens `native100_r3_mesec56_20261214`: the corrected
metadata-preparation/GPT-5.6 classification-only rerun. The previous
`native100_r3_20261214` snapshot remains available for comparison.

The branch includes the native100 result and the historical native16 review
snapshots available on the server, including r3, r6, r7, r8, V2 and earlier V3
experiments. Historical incomplete runs keep their saved status and partial data.

The name `native16_mesec_matched_20261212` seen in an older local menu was not
found in the server's saved snapshots or Git history. If it was an untracked
local export, check the stash created before resetting the local branch.
The viewer will discover it once its original folder is restored; no replacement
dataset or labels have been fabricated under that name.
