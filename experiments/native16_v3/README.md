# Native16 V3: fair static versus adaptive diagnostic questions

## Evidence correction for saved classifications

`reclassify_saved.py` can rerun classification from published original evidence
and saved probe observations on Windows without native models or a GPU. It uses
the snapshot's configured model and the same four-request classification ceiling
for both B1 and B2. Human Gold is not read by this runner. Invalid supported
proposals trigger the existing bounded correction loop; repeated invalid quotes
produce a recorded classification error instead of a successful empty result.
Unknown remains valid when original evidence cannot establish a mechanism.

Preflight makes no model requests:

```bash
python -B experiments/native16_v3/reclassify_saved.py \
  --snapshot result/question_generation/native16_v3_fair_20261212_r3 \
  --output-dir outputs/question_generation/native16_v3_evidence_review_20261212
```

After configuring `OPENROUTER_API_KEY`, add `--execute` to perform inference.
Use `--cases 2 --arms b1 b2` to run only the same selected case in both arms.
The output directory must be separate from the original snapshot. Results are
kept separately until evaluated and incorporated into a reviewed viewer run.
The incomplete B1 case 6 has no saved classifier input and still requires its
native HippoRAG interview to finish first.

The historical experiment description follows below.

This version preserves V1/V2, historical B0 and human Gold. It evaluates 16 frozen
original exchanges under **B1 and B2**, with **six whole-case workers** sharing an
exclusive GPU queue. Each condition has one to six accepted answered probes and
identical per-role request ceilings, native backends, verifier, semantic taxonomy,
classifier and review. The comparison changes question selection: B1 precommits
its full reviewed list before native probe execution; B2 selects the next question
from previous scoped observations. B1 is an Xie-inspired static diagnostic
comparator, not an exact replication of the published open-ended coverage study.

Protocol revision V3.2 (`native16_v3_fair_20261212_r3`) follows stopped live smoke
runs. The smoke artifacts and paid caches remain in separate r1/r2 directories;
they are excluded from the paired V3.2 scores. Revision fixes prevent native RAG
being asked private user-clarification questions, require an exact asserted claim
for claim-verification category, and retain a valid nonempty static plan when
later drafts are exhausted. Both arms record that bounded stop as incomplete
coverage, not a claim that every uncertainty was resolved. Zero-question drafting
still fails. All revised code is frozen in a new output directory.

V3.2 frames paraphrased questions with any missing protected wording from the
shared user intent, then reviews semantic relevance before acceptance. This
avoids rejecting a valid paraphrase merely for its wording; it does not establish
relevance by string matching. The same transformation applies to both arms.
Only exact raw model requests and identical selected native requests may reuse
the stopped r2 cache. All replies are revalidated; no prior question decisions,
interviews or labels are imported. B1 selects its entire list before native
cache results can be exposed. Cached usage is distinguished from new billing.

E1, E3 and E11 are excluded. E2 stays available but requires original chunk/source
evidence. Intent is extracted without the evaluated answer or retrieved text and
shared across both conditions. Protected named concepts and user/history quote
anchors are enforced. The classifier receives no condition name or human label.

## Evidence policy

- Original candidate pool, original context and original answer are queried as
  separate frozen evidence scopes for the same generated factual question.
- Native follow-ups use fresh retrieval, but their answers get an independent
  source check. New evidence does not establish historical generator access.
- A failed evidence contract is saved as **unknown/needs_review**, never silently
  accepted as support. Exact citations establish provenance, not semantic truth.
- E8 requires selected misleading text, original reranking evidence and an
  original-answer link. Reference-document counts assign no V3 failure labels.
- E9 follows corpus/essential-ambiguity scope, not context-only absence. Optional
  assertions in an answer do not become requirements of the user.
- E12 requires sufficient original support for an essential omission. The
  annotation definition of an otherwise supported partial answer is retained;
  total omission/refusal disagreements are not tuned to the 16 Gold examples.
- **Original full index records remain unavailable in these artifacts. E4 stays
  unknown without verified original index membership.** A corpus-verified
  reference passage is not promoted to evidence that it was in the old index.
  This limitation is identical for B1/B2 and can reduce recall versus Gold.
- An optional, bounded three-generation replay tests a preselected suspect:
  baseline, remove suspect, remove matched control. It preserves the original
  question/history, uses no fresh retrieval, retains useful support, and rejects
  mixed-content or inadequate-control plans. **Historical generator equivalence
  is not certified**, so these are conditional diagnostic effects, not proof of
  the historical cause. One baseline/control group does not establish a universal
  causal effect or remove every ordering/length confound.

This implements an observational/conditional diagnostic protocol informed by
[Xie et al.](https://aclanthology.org/2025.naacl-long.301/),
[Q²](https://aclanthology.org/2021.emnlp-main.619/),
[RAGChecker](https://arxiv.org/abs/2408.08067), and
[Leung et al.'s taxonomy](https://aclanthology.org/2026.eacl-long.147/).
The complete research rationale and identifiability limits are in
[the research memo](../native16_v2/analysis/RESEARCH_QG_ATTRIBUTION.md).

## Fairness and measurement

The static planner sees original information and already planned questions, but
never probe responses or scope checks. Its saved list has a content hash and a
timestamp preceding the first native probe. The adaptive planner sees outcomes;
its question, dependency and target requirement are reviewed under the same rules.
All raw observations and caches are retained. Resumption reuses accepted/native
and validated model outputs rather than restarting paid work.

The primary score uses **the same completed paired cases** and excludes the
existing case 15 answer-variant alignment issue. All-16 scores are provisional.
Missing Gold-positive labels in classified cases remain false negatives. Human
Gold is never edited. Historical B0 is displayed/preserved as context, not
presented as a V3 same-policy causal baseline.

`common.py` declares all budget ceilings. One generated question may require
several verification calls; their costs are recorded separately from Q&A count.
Ceilings are identical, actual spending can differ with stopping/repairs. Job
order is randomized reproducibly before outcomes with seed 20261212. These 16
cases are development data; this run cannot establish held-out generalization.

## Offline checks and running

```bash
python3 -B -m unittest discover -s experiments/native16_v3/tests -v
```

Preparation requires a separate new directory and preserves the virtual
environment entry point instead of resolving its executable symlink:

```bash
python3 -B experiments/native16_v3/prepare.py \
  --parent /home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212 \
  --output /home/sp2026rageval2/DFARag/outputs/question_generation/native16_v3_fair_20261212_r3 \
  --python /disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python \
  --reuse-cache /home/sp2026rageval2/DFARag/outputs/question_generation/native16_v3_fair_20261212_r2
```

The prepared `.engine/run.py --experiment <directory>` defaults to an offline
hash/report check. `--run` explicitly starts model requests and native GPU stages.
Run `run_screen.sh` once inside screen; its single driver owns six workers.
An existing OpenRouter credential must be inherited without storing it in Git.

`publish.py --experiment <directory> --watch --push` exports named review artifacts
only and publishes each completed classification batch, with a final complete or
incomplete status. Caches, logs, credentials and model assets are excluded.
All Native16 experiments use one viewer at **http://127.0.0.1:8773/**.
Choose V1/V2/V3 from **Question run**. Start it once from the repository root:

```bash
python -B -m Question_generation.B2.interview_server \
  --output-dir result/question_generation/native16_v3_fair_20261212_r3 \
  --runs-dir result/question_generation --port 8773 --open-browser
```

Windows users can run **`START_NATIVE16.bat`**. The older version-specific
launchers are aliases for this same entry point. Stop the previous viewer once
before starting the updated server after pulling. New published runs are
discovered on reload without opening another server.
