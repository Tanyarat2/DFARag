# Native16 B2 V2 — minimum one answered diagnostic probe

V2 is an isolated experiment based on the exact frozen runtime of
`b2_native16_corpus_rerun_20261211_2305` (published commit
`230a6201c33d72c82f37beff413205e31128926d`). The existing project modules, V1
interviews, V1 classifier results, historical B0 predictions and human Gold are
preserved. This directory includes the frozen runtime so an older checkout or
unrelated working-tree changes cannot silently alter the new experiment.

Status: offline validation passed (22 tests and real-artifact preservation checks).
Live execution has been started in screen `b2_native16_v2_run` with four workers.
See the published result snapshot for the latest saved status; metrics remain
partial until all 16 paired classifications complete.

## Live execution and local results

The experiment runs at
`/home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212`.
The local viewer runs in screen `native16_v2_local` at http://127.0.0.1:8773/ and
reads live checkpoints. Attach to the runner with `screen -r b2_native16_v2_run`.

`run_screen.sh` starts the single driver, retains its exit code, then exports,
commits and pushes the result to `Questin_generation_ps`. Incomplete
outcomes are published with their actual status. `publish_results.py` exports
only named result files; caches, credentials, model assets and logs stay private.
The final publication exit code is saved as `publish_exit_code.txt`.

After pulling `Questin_generation_ps` on another computer, run `START_NATIVE16_V2.bat` on
Windows, or:

```bash
python3 -B -m Question_generation.B2.interview_server \
  --output-dir result/question_generation/native16_v2_min1_20261212 \
  --runs-dir result/question_generation --port 8773
```

Reload the page to see newly saved checkpoints. Fetch and fast-forward this
branch again after completion to get the final published snapshot.

Completed B2 cases are also published incrementally by `watch_publish.py` in
screen `native16_v2_publish`. This process makes no model requests: it verifies
saved classification fingerprints, refreshes the report and Gold metrics, then
pushes each newly completed batch. Publication is serialized with the runner's
final push.

The first live run exposed a missing `Failure_data` mount used by the static
report. The mount has been restored without changing frozen inference code or
inputs; preparation now includes it. The initial driver's report exception can
surface when its worker pool finishes. The publisher verifies all saved outputs
and records `reporting_recovered` and the original exit code when finalizing
that outcome. It marks completion only if all 16 interviews and classifier
fingerprints pass validation; it never regenerates Q&A or reclassifies a case.

## Changes

- Every **completed** case must have at least one reviewer-accepted question and
  a nonempty answer from its native RAG backend. Maximum six answered probes;
  rejected drafts do not consume that limit. Empty output before the minimum is
  retried, then recorded as `generation_failed`, never `complete`. Exhausted
  drafting after an answer stays `partial`. Neither state qualifies for B2
  classification or a fully completed experiment. Retries retain their audit
  trail and resume accepted answers instead of discarding paid work.
- Generator and reviewer recover the current information need from the query and
  preceding user turns. Acknowledgments retain the prior goal; an unrelated
  failed answer cannot redefine it. Preserve exact metric names and disambiguate
  an unclear version's product before assuming a shared product. Repair a
  rejected question's wording, category or premise while preserving its material
  factual target; do not manufacture quota-filling questions.
- Corpus passage IDs are verified against passage and document corpora. RAPTOR
  summary ancestry gives **possible** document membership, not proof that every
  source fact survives summarization. Conservative bounds permit a threshold
  decision only when it follows despite that uncertainty. Missing or unverified
  reference sets still produce `unknown`.
- The classifier receives a canonical evaluator-reference citation catalog.
  A document ID can resolve to a passage ID only when its unchanged, exact quote
  uniquely identifies a verified passage in that document. Ambiguous or inexact
  quotes stay invalid. These references never become original generator input
  or answerability evidence merely because they appear in that catalog.
- Exact reference-chunk observations are separate from document-level failure
  decisions. A missing chunk does not automatically imply a missing document or
  lost semantic support.

The numeric rules remain: E4 reference-document recall below 1; E7 at least 50%
loss of retrieved reference documents; E8 fewer than two distinct retrieved
reference documents in the first three of five ordered selected results.
In particular, the existing E8 rule can flag queries with only one reference
document. Resolving that taxonomy/annotation issue needs a separate version;
this version does not change thresholds to match the 16 examples.

## Preservation and comparison

Verified backup on the experiment server:

```
/home/sp2026rageval2/DFARag/outputs/experiment_backups/native16_corpus_v1_20261212_before_v2.tar.gz
```

SHA256:
`4c373a8e924fc545548d3e9a5d5621cedf9cef76724b12feeb3a9dbd6fdf5c68`.
The adjacent `.manifest.json` lists 885 archived regular files, their hashes,
symlinks and exclusions. Paid request caches, outputs, logs, code and Gold are
included. Regenerable model caches and immutable external model/index mounts are
excluded; symlinks were not dereferenced. Every archived regular file was checked.
V1 remains in place. Subsequent preservation checks exclude mutable `.log` files.

B0 and Gold are copied byte-for-byte. New B2 has separate interviews, classifier
results, checkpoints and cache namespace. Questions/probe answers use the same
native backends as V1; the question/reviewer/classifier model remains
`openai/gpt-6-luna`. Four whole-turn workers share one exclusive GPU-stage queue.
All new writable caches and results live inside the new output directory.

The main comparison remains the same 15 aligned cases; case 15 (SelfRAG C01 T3)
has the existing answer-variant alignment caveat. Report all-16 scores separately
as provisional. Partial-run metrics describe completed pairs and cannot be
presented as full-set results. Missing/unresolved Gold-positive labels in a
completed classification remain false negatives. Any gain is a combined V2
pipeline change, not an isolated causal effect of question generation.

## Offline checks

From the checkout containing this directory:

```bash
python3 -B experiments/native16_v2/tests/test_v2_conditions.py
```

22 tests pass. These use fake generation/review/RAG callbacks, including zero
questions, repair after rejection, resume, pending empty RAG responses, six-probe
limits, partial drafting failures, invalid quote aliases and threshold decisions
across possible document-membership sets. No API key, GPU or model is needed.

Real-artifact validation additionally verifies unchanged V1 files/B0/Gold, all
16 original inputs and passage ordering, C33 conservative summary thresholds,
C08's exact quote with its canonical passage ID, and C09's document-versus-chunk
granularity. C09's `ibmcld_13493-7-1679` reference chunk was never in the original
candidate list; a different chunk from that document was retrieved and selected.
It is not a chunk lost during reranking.

```bash
python3 -B experiments/native16_v2/tests/validate_prepared.py \
  --experiment /home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212 \
  --backup-manifest /home/sp2026rageval2/DFARag/outputs/experiment_backups/native16_corpus_v1_20261212_before_v2.manifest.json
```

The prepared directory contains `offline_validation.json`. It records component
checks, not model predictions.

## Preparing and later executing

`prepare.py` uses the standard library, performs no model calls and requires a
new output folder. `--python` selects the existing environment for later
execution; it does not execute that interpreter during preparation.

```bash
python3 -B experiments/native16_v2/prepare.py \
  --source-experiment /home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_corpus_rerun_20261211_2305 \
  --output-dir /home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212 \
  --corpus-root /disk/sp2026rageval/winny/github_jaist/benchmark/mt-rag-benchmark/corpora \
  --raptor-source Failure_data/RAG_N/Raptor.jsonl \
  --python /disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python
```

That exact output directory is already prepared; do not prepare over it.
The manifest freezes code, driver, original inputs, prepared corpus evidence,
B0 and Gold. Incompatible policies/checkpoints require a new directory.

The prepared `RUN_COMMAND.txt` contains the explicit future execution command.
`run_experiment.py` defaults to dry-run; `--dry-run` verifies the hashes without
model calls. Only `--run` starts paid requests and native GPU stages, requiring
`OPENROUTER_API_KEY` already inherited from the launch environment. For this
continuation, the existing V1 screen's OpenRouter credential was passed in
memory to the new screen without printing or saving it. Its four workers are built into one
driver: do not launch four driver copies or start another resident GPU model.
The offline validation commands themselves perform no execution or push.
