# Annotation server

RAG answers on `/run/<run>` render Markdown headings, emphasis, lists, tables,
links and code blocks. Local bundled libraries keep exported pages usable
offline. Rendered HTML is sanitized, while saved answer text and whole-answer
citations retain the original Markdown. Sentence highlights and selected-text
citations work across formatting; gold answers and evidence passages stay as
recorded text.

RAG answers in Annotator overview (`/review`) use the same bundled Markdown
parser and sanitizer, including offline review snapshots. Copy all retains the
original answer text; formatting does not change saved answers or decisions.

## Annotator overview

Both `/review` and `/results` have a **Dataset** selector for `C_ data`,
`convos_ data`, `Conversation_ data` and `RAG data`, defaulting to `RAG`. The
RAG group includes the `Raptor` run and discovers additional top-level runs
with RAG metadata or `rag` in the run name, while leaving the three existing
run families separate. Missing run folders are skipped with a warning. The
selection is kept in the page URL and in links between the two pages. For
example, `/review?dataset=RAG` opens the RAG runs. Method and search filters
survive switching datasets.
Review opens with **One incorrect turn per conversation / Any coverage**.
PS, KH and WN share the earliest incorrect turn that no annotator has dismissed.
When any one annotator marks that turn `not_a_failure` or `excluded`, the shared
queue advances automatically to the next incorrect turn for everyone, even if
another annotator has assigned an E-label. If no incorrect turns remain, one
completed entry stays on the last dismissed turn. Previous labels and turns are preserved.
Use **Previous dismissed turn** beside the turn information to revisit an earlier
incorrect turn marked Not a failure or Excluded by any annotator. It opens
that turn with saved decisions intact, preserving the conversation list and all
filters. In the one-turn queue it temporarily replaces only that conversation's
displayed entry. It remains on that turn
during live refresh and edits. **Current review turn** returns to the shared
queue. Removing every dismissal on an earlier turn makes that turn the shared
target again; later decisions are retained.
Saving a new Not a failure or Excluded selection advances to the shared target
from any queue view immediately after the save succeeds, even if the subsequent
refresh is unavailable. Browsing a dismissed turn or editing its notes alone does
not move the page. An exhausted conversation displays a notice that no incorrect
turns remain; correct turns stay accessible in the full history.
Choose **All conversations and turns** to open the full history, including
correct and unjudged turns. The backend still supplies every input turn; filters
only control the displayed queue. Shared annotator dashboard
counts still include only turns labelled by all three people. Existing imported
convos labels remain attached only to their matched first turns; later turns
start unlabelled. Finish pending saves before switching datasets.

`Conversation_ data` currently contains **HippoRag and Raptor only**, using
`judge_run/runs/Conversation_HippoRag` and `Conversation_Raptor` (no model suffix).
Open `/review?dataset=Conversation_` or `/results?dataset=Conversation_`.
Every input turn is retained, even without a judgment or human label. Review
edits and both agreement sources use the selected run's own annotation files.
The available Method choices follow the selected dataset.

For Conversation inputs, **Retrieved Passages** reads the matching 20 candidates
from `conversation/<backend>/<domain>/candidates.jsonl`. **Selected Context**
keeps the five passages in `dataset/multi-turn2/<RAG>.jsonl`, including their IDs
and order, after matching the question, answer and context exactly. Candidate
matching also requires the backend, collection, task ID and question. These two
evidence lists retain separate source provenance; selected context never fills
in a missing candidate pool. Gold answers and verified reference passages remain
separate from both lists.

The `RAG data` runs `Vector`, `HippoRag` and `Raptor` automatically read their
matching `dataset/multi-turn3/vector.jsonl`, `hipporag.jsonl` and `raptor.jsonl`.
Each turn displays the recorded 20 retrieval candidates, retaining IDs, retrieval
and reranking ranks/scores, alongside the five selected context chunks in their
recorded order. Candidate matching requires backend, domain, task ID, conversation,
turn, question and answer; selected context additionally requires an exact text
match. These runs use their native candidate files instead of older conversation
candidate pools. Source changes invalidate the live page cache on the next
request, so refreshing loads updated evidence without a separate import command.
Restart a running annotation server once after updating its Python code.

The generated turns in `C_` instead load selected passage IDs from
`dataset/multi-turn/<RAG>.jsonl`, with the same exact content checks. Passage
counts follow that source: Vector has five, HippoRag has five (one turn has no
passages), and Raptor/SelfRAG have ten. Original conversations imported from
`convos_` retain their own original selected context. The two generated dataset
families never borrow selected passage metadata from one another.

Preview or apply the additive import of original first-turn-incorrect `convos_`
conversations and their matching first-turn decisions:

```powershell
python -B annotate_server/manage.py merge-conversations
python -B annotate_server/manage.py merge-conversations --apply
```

This preserves existing inputs, judgments and decisions, reports same-ID content
conflicts, and copies no labels to later turns. It checks first-turn question,
answer, context, gold, answerability and history before importing human decisions.
The full original conversation and evaluation are copied for each added ID;
scores and historical thresholds are unchanged. No model calls are made.
Replaced files are backed up under `judge_run/.conversation_import_backups/`.
Each run has `imported_first_turn_failures.json`; the combined audit report is
`Annotate_result/Conversation_first_turn_import.json`. Running the import again
without new source data makes no changes.

The **Conversation progress (PS, KH and WN)** section has one bar per RAG in the
selected dataset. A conversation counts as complete only when all three people
have saved a decision on its current shared judge-incorrect turn; their labels need not
agree. One or two completed people do not complete the conversation. The
denominator counts conversations with at least one incorrect turn; the total
number of conversations, including all-correct ones, is shown separately.
Each person's decision uses the same completion rule as the run annotation page
(failure labels, alternative outcomes, a correct human decision, a gold-answer
error, or an incorrect human decision with a legacy label). Method selects which
RAG bars are shown. Queue, coverage and search filters do not change the totals.
Autosaves and external review edits update the bars automatically.

The `C_` selection uses `C_Vector_q3_32b`, `C_HippoRag_q3_32b`,
`C_Raptor_q3_32b`, and `C_SelfRAG_q3_32b`; `convos_` uses their original
`convos_<method>_q3_32b` runs. Review edits, live polling, and both agreement
sources follow the selected dataset. Saves write only the corresponding
`annotations_<run>_<annotator>.json` export. The two datasets remain separate,
and `Failure_data` rebuilds use only the current `RAG` dataset and its exported
`Annotate_result` decisions. Historical families never supply failure records.

If a historical live-save JSON file cannot be read, agreement for that method is
shown as unavailable, with the affected annotator named. Other methods and
Exported results remain available; the unreadable file is left unchanged.

Original saved decisions for turn 1 of first-turn-incorrect `convos_`
conversations can be imported with:

```powershell
python -B annotate_server/manage.py import-first-turn --apply
```

The import checks the exact first-turn question, answer, context, gold and
answerability before copying. It preserves existing C decisions and the original
convos files, and seeds both C exports and C live-run annotation saves. Decisions
for regenerated answers with different evidence are skipped and recorded in
`Annotate_result/C_first_turn_annotation_import.json`. Without `--apply`, the
command previews the changes. Later review edits and live-run saves remain
separate sources.

Open `/review` to see three English dashboard panels for PS, KH and WN.
All three panels are visible immediately, side by side on desktop and stacked
on mobile. Each value counts turns, not saves or clicks. The shared cohort is
counted once per person, so everyone has the same total, while label counts can
differ.
Each panel has a **Download PNG** button that saves that person's complete
dashboard, including totals, methods, E-label charts and outcome breakdown, as
a high-resolution image. Export uses the current saved dashboard values and
works on the live server and offline snapshot without network dependencies.
Each panel shows shared annotated turns, turns with E labels, and all remaining
turns under the retained title **No failure or excluded**. This total includes
Outside taxonomy, Insufficient evidence and other decisions without E labels,
counting each turn once. Individual outcomes remain separate in the breakdown.
Each panel also shows
counts by method, an E1–E16 frequency chart and special outcomes. Label percentages use
shared turns as the denominator; multiple labels on one turn count separately
in the chart. All three people's turn totals match because the cohort is shared,
while their label distributions can differ. The dashboard
stays above the decisions and evidence on the same page. Queue filters do not
change these totals. Successful saves update counts immediately; external export
changes arrive through the existing three-second refresh.

If an already-running server supplies an older dashboard data format, the page
rebuilds these summaries from the saved per-turn decisions in that same response.
This keeps updated templates compatible until the Python server is restarted.

Counts use only turns in `Annotate_result` with a saved decision from all three
annotators for the same method, conversation ID and turn. If anyone has not
annotated a turn, it is excluded from everyone's total. Labels need not agree.
Labels, special outcomes and correctness decisions count; multiple labels still
count once. Notes, flags and review marks alone do not count. The summary shows
shared turns and their three individual decisions. Missing profiles make that
method's shared count zero for everyone. The review queue defaults to **One
incorrect turn per conversation / Any coverage**; other queues remain available
for finishing incomplete work, without changing the shared overview totals.
Live run autosaves remain a separate source. Regenerating `review.html` includes
the same overview as an offline snapshot.

## Edit decisions during review

Open a specific turn with `/review?method=HippoRag&conversation=C58&turn=5`.
Direct links select the method and conversation, show any decision coverage,
and scroll to the requested turn, including review targets with cleared labels.
Opening a link does not restore or change saved decisions.

From the project folder:

```powershell
python -B annotate_server/annotation_server.py --port 8766
```

Open <http://127.0.0.1:8766/review>. Choose a method and turn, click **Edit** on
PS, KH, or WN, revise the labels or notes, then click **Save decision**. This
writes directly to that person's matching JSON file in `Annotate_result`.
Other turns, citations, historical labels, and unedited fields are preserved.
Missing reviewer records can be added through their own card.

Before replacing an existing file, the server saves its previous complete contents
under `Annotate_result/.review_backups/<method>/`. These local recovery copies are
ignored by Git. Saves use atomic file replacement. If the decision changed since
you opened it, your draft stays open: click **Load latest decision**, review it,
and save again. A failed save leaves the draft available for retry.

The review rereads exported decisions every three seconds, including files
replaced with the same name. Polling waits while the edit dialog is open. New
labelled turns load their evidence when they appear. The agreement page at
<http://127.0.0.1:8766/results> updates automatically using **Exported results**.

Recommended workflow: collect each annotator's initial export, then make review
corrections on `/review` and use notes to record the reason. Keep these reviewed
exports as the current results. You do not need to delete files or repeatedly
export and replace JSON. The original `/run/...` annotation workspace keeps its
separate autosaves; exporting an older workspace over a reviewed result would
replace those review corrections.

The generated `Annotate_result/review.html` remains an offline snapshot. Its Edit
buttons are disabled and its link opens the editable server page. Regenerate that
snapshot when you need an updated offline copy. Restart an already running server
after installing these code changes to enable `/review`.

## Live agreement results

Start the annotation server and open <http://127.0.0.1:8766/results>, or click
**Live agreement results** from the run picker or an annotation page.
The page rereads annotation files every three seconds without restarting the server.
Choose HippoRAG, Vector, or Raptor and either exported files from `Annotate_result`
or live saves from each run's `annotations` folder. Sources remain separate.
Use `--results-dir /path/to/Annotate_result` to read exports from another folder.

The default sample follows WN's record keys and order, matching the supplied
70-turn HippoRAG report. **All annotators' records** uses the union of matched
conversation ID and turn keys. Shared C-numbers stay fixed across methods.
Comparison-row search and **Differences only** affect the row table, not the statistics.

For each E1 through E16, the page reports pairwise yes/no agreement and Cohen's
kappa, labels below 0.700, and frequency-weighted means. Only explicit E-label
sets and No failure count as scored decisions. Excluded, Insufficient evidence,
Outside taxonomy, missing, conflicting, and unsupported labels are omitted from
the affected pair. No failure is an all-zero E-label decision. Constant agreeing
decisions have undefined kappa and display N/A. Weighting uses the number of
turns where either annotator selected the E, excluding undefined kappas.

Three-person counts include exact sets, shared E tags, no common label, special
statuses, and missing decisions across the whole selected sample. Missing Raptor
profiles remain missing. File-read failures retain the last successful display
with an error indicator while polling retries. No result or annotation files are
changed by this page.

## Compare exported results

Conversation numbers are shared across methods. The fixed mapping in
`conversation_numbers.json` preserves the 110 Vector conversation numbers;
HippoRAG and Raptor use those same numbers for matching original IDs. Filtering,
review coverage, and method changes do not renumber conversations. The review
page shows and searches these numbers. A copy of the ID-to-number mapping is
generated at `Annotate_result/conversation_numbers.json`.

Annotation-server JSON/CSV exports and future autosaves include
`conversation_number` alongside the original ID. Existing exports in
`Annotate_result` have also been numbered. IDs and turn numbers remain the keys
used to match annotations. Restart the server and refresh the page to use the
new numbering; regenerate older static annotation pages as needed.

Open [../../Annotate_result/review.html](../../Annotate_result/review.html) directly in a browser.
This read-only, offline page compares PS, KH, and WN in short cards above the question and shows the
question, RAG and gold answers side by side, retrieved passages, selected context,
and gold documents. Decision cards stay side by side, with scrolling for long notes.
All passage text is expanded. Retrieved and selected passages matching a verified
gold document have an amber background and a **Gold document** badge. Matches use
the document ID or identical passage text ignoring whitespace, never title alone.
Exact gold text is also highlighted in yellow inside retrieved and selected
passages. Longer passages containing a gold excerpt receive a **Gold excerpt**
badge. Each column shows its gold-match count or states that no match was found.
Left and right arrow keys move between incorrect turns. Keys remain available
for typing and selecting options inside the filters.

The default **Any annotator** queue includes all incorrect turns with at least
one saved label. Select **All 3 annotators** to require a label from everyone.
Missing decisions remain visible in their own cards. A review checkbox or flag alone
does not count as a label. Missing evidence is identified explicitly, and
retrieval experiments are distinguished from the saved answer's context.

Regenerate after changing result exports:

```bash
python -B annotate_server/make_result_review.py
```

The builder reads annotations from `Annotate_result` and matches run, conversation
ID, and turn against `judge_run/runs`. Files whose run name differs from their
folder are skipped with a source warning. Use the actual exports for each method
and annotator so that comparisons include the correct decisions.
The generated HTML embeds its data and needs no server or network connection.
Regeneration replaces `Annotate_result/review.html`, leaving source exports intact.

Check this page with:

```bash
python -B -m unittest discover -s annotate_server -p test_result_review.py -v
```

This folder contains the live annotation server, HTML generator/template, annotation
storage, and their tests. Judging and recovery commands live in
[../../judge_run](../../judge_run/README.md).

Use Python 3 and the standard library; no package installation or judge API key is
needed. Choose a live server for autosave on this machine or a static HTML page for
reviewers who should work without a server.

## Start the server

From `annotate_server`:

```bash
python3 -B annotation_server.py
```

Open <http://127.0.0.1:8766/> and select a run. From the repository root, use:

```bash
python3 -B annotate_server/annotation_server.py
```

The server uses port **8766**. With VS Code Remote SSH, forward remote port 8766
to local port 8766 and open <http://127.0.0.1:8766/>.
By default the same server accepts both `127.0.0.1` and `::1` on that one port,
so forwarding can use IPv4 or IPv6 loopback. Both addresses use the same saved
annotations and run cache. It does not bind the LAN. `--host 127.0.0.1` selects
only IPv4 explicitly. If a blank browser page never reaches the server log,
check the VS Code Ports panel's Local Address and any local proxy/VPN settings;
request logs are flushed immediately for diagnosis.

The default run directory is `judge_run/runs`, resolved relative to the script,
so it works from any working directory. To use another run directory:

```bash
python3 -B annotation_server.py --runs-dir /path/to/runs
```

The server reads the most complete valid output from each run's `out.mtrag.json`,
`out.mtrag.recovery_*.json` and `out.mtrag.resume_*.json`, preferring the
published file when coverage is equal. Snapshots must match the run's input.
Result files are read without rewriting them. The source filename and partial
coverage stay recorded. Refresh the page to load new results. Human edits
autosave under the selected run's `annotations/` directory.
No judge API key is needed. Restart the server after changing the Python or HTML
UI files, then refresh the browser.

The live page initially downloads the full turn list and the first conversation.
It displays the conversation and starts corpus search immediately while saved
reviewer annotations load in parallel. You can read, scroll and browse turns during
that request. Annotation edits, citations, imports and exports wait for the saved
profile to prevent overwriting work or exporting incomplete labels. The form
unlocks when that request finishes; a connection failure falls back to the separate
browser copy and shows a notification.
Other conversations load when selected, including their answers, selected context,
gold evidence, and full turn history. Corpus search runs on the server and returns
up to 30 matching passages, so the annotation form is available while matches load.
Repeated navigation reuses downloaded conversations and the existing sidebar.
Collapsed conversations render only their header; turn cards are built when
expanded. Expanding a conversation starts downloading its details in advance of
selecting a turn. All counters and filters still use the complete run.

The server compresses responses for browsers that support gzip and caches the last
four runs. Changes to judge inputs, results, gold evidence, or conversation archives
invalidate the cache on the next request. Original conversation exports are discovered recursively in flat or backend/domain
folders. One cached reader supplies both passage-archive provenance and original
generation passage IDs. Official corpus indexes replace the archive as the corpus
search source; source exports still provide generator-context provenance.
Human annotations load separately; autosave and exports include annotations for
every turn, including unopened turns.
Static HTML exports embed all conversations and a BM25 search snapshot of official
corpus passages (top 10 per turn), or the recorded passage archive as a fallback.

## Install the IBM benchmark corpus

From the repository root:

```bash
python3 -B annotate_server/corpus_store.py --download
```

This explicitly downloads and indexes IBM's four passage-level collections at a
pinned Git revision. Restart the server, then refresh the browser. The corpus panel
uses the official collection matching each turn. See [corpus setup and provenance](../../corpora/README.md)
for counts, source revision, ranking, and offline snapshot limits. Review requests
use local indexes and make no external API calls.

## Generate a static annotation page

From `annotate_server`:

```bash
python3 -B make_annotation.py --work-dir ../judge_run/runs/conversation_new
```

This writes `annotate.html` inside the run folder and refuses to overwrite an
existing file. Use `--output /path/to/new.html` to choose another output path.
Static pages save drafts in the browser; export JSON or CSV for a portable copy.
Regenerate to a new file when the UI changes.

The tools read shared gold evidence from `judge_run/gold_support.json` and passage
snapshots from `conversation/*.json`. Reference evidence is attached only when
the task ID, question, and gold answer match. Build the index using
`judge_run/import_gold_support.py` as described in the judging README.

## Send a review file to a friend

From the repository root, generate a page for the same run you are reviewing:

```bash
python3 -B annotate_server/make_annotation.py --work-dir judge_run/runs/convos_vector_q3_32b
```

Send only the resulting `judge_run/runs/convos_vector_q3_32b/annotate.html`. The
updated `annotate_share_ibm.html` in that run includes the new layout and IBM corpus
excerpts; `annotate_share.html` remains an earlier review snapshot.
Your friend opens the downloaded file in Chrome or Edge, chooses their profile
(for example KH while you use PS), and annotates the agreed set of turns. They do
not need Python, the source files, or a running server. Neither person's server
needs to stay running for offline review.

Each reviewer should click **Export JSON** regularly and return their own
`annotations_<run>_<annotator>.json`. Browser drafts are not written into the HTML
file and do not travel when that file is copied. You can import the returned JSON
into the live page; profile tags route records to the correct reviewer. Imports
replace annotations for the matched turns within that profile, so export a backup
before importing revisions.

For agreement analysis, keep the run, page snapshot, and reviewed turn set fixed.
Match exports by conversation ID and turn; compare only pairs with both labels.
Use pairwise Cohen's kappa for Correct/Incorrect. Multiple failure causes require
separate comparisons per cause. Preserve independent exports before adjudication.
The live agreement page calculates binary per-E kappas and weighted means.

## Annotation workspace

The compact sidebar leaves more space for scrolling conversations and turns.
Each conversation shows a readable name from its first question, a stable number
such as **C01**, and its original ID (hover to see a long ID in full). Search by
name or number to find every turn in that conversation, or search by ID or question.
Names and numbers are navigation aids; annotation exports still use the original
conversation ID and turn. Sticky headers keep the selected turn visible when navigating.

The review queue groups turns under their conversation ID. Green turns have an
mtRAG conditioned score **>= 0.7**; red turns have a score **< 0.7**. Exactly 0.7
passes, and turns without a valid score stay neutral. The displayed label follows
this cutoff even when an older saved label used a different threshold. The result
files are not rewritten. Every turn has a collapsed **Show mtRAG judge assessment**
toggle containing the score/conditioning reason, saved judge explanation, all
statement checks, and score calculations. The toggle starts closed for each turn
and annotator; its state is remembered during the page session and resets on reload.
The question panel does not repeat the judge badge. Queue labels and colors still
show judge results. **Judge guideline** and
**Failure guideline** at the top left open the scoring rules and failure evidence
requirements.

Select **PS**, **KH**, or **WN** in the annotator dropdown. Everyone sees the same
conversations and can review the same turn independently. Switching profiles
keeps the selected turn and restores that person's labels, notes, gold review,
citations, and progress. The annotation bar stays on the right on desktop and
stacks below the comparison on narrow displays.

The sidebar tracks two independent measures for the selected reviewer:

- **Failure labels:** one target per conversation, at its earliest turn whose mtRAG
  conditioned score is below 0.7. Selecting at least one failure checkbox on that
  turn counts it once, including Outside taxonomy or Insufficient evidence.
  A Correct/Incorrect decision and the review checkbox are not required for this
  counter. Correct alone (including its automatic Not a failure value) does not
  count. Later incorrect turns do not add labels. Conversations
  with no judge-marked incorrect turns are excluded from this denominator.
- **Review queue:** reviewed turns across the entire run. Use **Reviewed**
  to mark any turn, including a later or unlabelled turn. Every reviewed card shows
  **✓ Reviewed**. Checking review completion alone never creates a failure label.

Each target has a **First incorrect** badge. Its conversation header
turns green when at least one failure checkbox is selected on that first
incorrect turn, and a **✓ Labelled** mark appears beside the conversation ID.
Clearing its last failure choice removes the label count and completion mark.
Conversations whose every turn has a valid correct mtRAG score
also have green headers, with **All turns correct**; they do not count as failure
labels or receive the annotation-completion mark. Missing scores remain neutral.
Colors and completion marks use every turn in the conversation, including hidden
or filtered turns. Collapsed groups hide their turn containers and have no empty
box or separator border.
Partly clipped collapsed cards are hidden at the scroll edges until scrolling
brings the complete card into view. Incorrect turn cards and their verdict text
remain red after labelling. Completion appears separately as **✓ Labelled** beside
the conversation ID and a green conversation header. Stored judge scores and
independent per-turn review marks remain unchanged.

Counts and target selection always use the full run, even when search or filters hide the
first incorrect turn. Review marks and both counters are separate for PS, KH, and WN.

The live server autosaves changed turns into separate files:

```text
judge_run/runs/<name>/annotations/PS.json
judge_run/runs/<name>/annotations/KH.json
judge_run/runs/<name>/annotations/WN.json
```

Changes merge by turn within the selected profile; they do not replace another
annotator's file or alter judge outputs. Browser backups use distinct
`annot:<run>:PS`, `annot:<run>:KH`, and `annot:<run>:WN` keys. Offline changes remain
pending and retry when the profile is reopened or another edit is made. The save
status in the right bar identifies the annotator and whether the work reached the
server. Static HTML saves only in that browser; JSON exports remain a portable
backup. Earlier shared browser annotations are retained at their original key;
**Copy earlier labels to PS/KH/WN** explicitly copies them into the chosen profile
without overwriting its existing work.

The **RAG answer appears directly above Find text** in the comparison panel; the
question stays in its own panel above. The complete
answer visible without an inner scroll box. Green highlights mark complete RAG-answer
sentences likely to match sentences in selected chunks; hover for the original chunk numbers.

The three evidence columns show **selected context**, **gold answer +
gold documents**, and **corpus evidence**. Selected chunks retain their recorded order, original chunk numbers and citation
locators. No comparison panel reranks evidence using the RAG answer.
Green highlights in selected passages, gold answers/documents, and corpus passages
mark whole sentences with substantial content-word overlap with a RAG-answer sentence.
Matching compares sentences individually, suppresses weak generic-word overlap,
and rejects pairs whose explicit numbers have no values in common. Yellow marks
show literal search matches, including within highlighted sentences. These likely
matches do not establish semantic support or actual model usage; paraphrases without
shared words may not be highlighted. Gold evidence keeps
its original order. Each column scrolls independently. On a narrow display, scroll
the comparison horizontally.
The gold answer is shown beside the RAG answer. Gold supporting documents appear directly in their evidence column, without a show/hide toggle.
Conversation history has a separate view; detailed mtRAG checks are inside the
judge toggle.

When installed, corpus evidence comes from IBM's passage-level corpus and is
searched with BM25 using the current and first questions. Search results retain
BM25 order with no answer-based reranking. The live page searches the complete
collection; static pages contain a labelled top-10-per-turn search snapshot.
Archive fallback and user-loaded files retain recorded order when filtered.

Without an installed official index, the panel falls back to RAG conversation
exports under `conversation/` (including backend/domain folders), separated by each export's conversation `domain`
and the run's recorded collection/dataset. The archive retains document IDs, titles,
source filenames, a recorded task ID, and file hashes. Exact ID/text duplicates
are merged; different text under the same ID is retained. These are **recorded
passage snapshots, not a complete original corpus or retrieval candidate pool**.
Archive absence cannot establish knowledge-boundary or retrieval failure.
The **Clear search** button clears manual corpus search and restores question
matches. Benchmark membership alone does not establish that a passage
existed in the original RAG's index or reached its retrieval candidate pool.

**Load corpus file** can temporarily use a local JSON array, a JSON object with a
`documents` array, or JSONL in the current collection. Each document needs a
`text`, `contents`, or `content` string; `document_id`/`id`/`_id` and `title` are
optional. Check the original corpus version yourself. Loaded files stay in memory
until reload; citations retain their source and document locator in exports.

The failure choices use the 16 errors from [Leung et al., *Classifying and
Addressing the Diversity of Errors in Retrieval-Augmented Generation Systems*,
EACL 2026](https://aclanthology.org/2026.eacl-long.147/):

| Stage | Codes and names |
| --- | --- |
| Chunking | E1 Overchunking; E2 Underchunking; E3 Context Mismatch |
| Retrieval | E4 Missed Retrieval; E5 Low Relevance; E6 Semantic Drift |
| Reranking | E7 Low Recall; E8 Low Precision |
| Generation | E9 Abstention Failure; E10 Fabricated Content; E11 Parametric Overreliance; E12 Incomplete Answer; E13 Misinterpretation; E14 Contextual Misalignment; E15 Chronological Inconsistency; E16 Numerical Error |

Names, codes, stage groups, and project evidence guides share one definition in
[`failure_taxonomy.py`](../failure_taxonomy.py). The paper's human protocol selects
the earliest faulty stage, then one or more types within that stage. The form groups these stages and allows optional stage filtering. It retains older selections across stages as saved
history; it never clears labels when merely browsing a different stage. The
**Save & next** action asks the reviewer to resolve cross-stage choices before
completing the guided review. Independent per-turn review checkmarks remain
available. The extra outcomes below are separate from the 16 errors.

Original pre-rerank candidates are absent from these exports. Selected context
and a fresh corpus search cannot distinguish retrieval from reranking failures.
E7/E8 require an actual reranker and its original trace. E9 means answering when
abstention was needed, not an unnecessary refusal. E10 concerns invented content
for an answerable query. Use the per-type evidence guide before selecting a cause.

### Failure annotation

All E1–E16 types appear immediately, grouped by the paper's four stages.
Each type has short, permanent plain-text comparison hints. They do not toggle,
open a popup, or change evidence. Stage filtering is optional. Detailed definitions,
examples, and limitations remain in **Failure guideline** at the top left.

1. Select one or more supported failure types, or **No failure** / **Exclude from annotation**.
2. Add notes or citations if useful. Correct/Incorrect review is optional and starts
   collapsed; saving a failure does not infer a human correctness label or change
   the saved judge assessment.
3. **Save & next** marks the turn reviewed, waits for the server save, and opens the
   next unreviewed turn in the current filters. Offline changes remain retryable.

Passages are separate bordered cards. **Used by generator** marks the recorded
final context. **Gold document** identifies matching reference documents; **Gold
supporting excerpt** highlights exact gold-passage text, ignoring whitespace.
These text matches are evidence aids, not automatic correctness judgments.

Retrieved context means the candidate list before final context selection.
A boolean `retrieved` flag does not supply that list. The `candidates.jsonl` and
`reranked.jsonl` files added in commit `93157a0` explicitly identify a
`new_retrieval_experiment` with `answer_generation_performed: false`; they are
displayed under **Retrieved context** inside the Corpus evidence block. **Corpus**
is a separate disclosure containing corpus search. Both start collapsed. Candidate
pools attach only when method, domain, task ID, and question match; order and
source metadata are retained. The Source disclosure preserves the experiment
metadata. These candidates do not replace the saved answer or selected context,
and matching text does not assign a Used by generator badge to these candidates.

Changing the stage view never deletes existing selections, notes, or citations.
Selected types appear as removable chips, including types outside the currently
visible stage. Multiple choices within one stage are supported. Existing
cross-stage records remain readable and exportable; the guided completion action
asks the reviewer to retain the earliest stage supported by evidence. Clearing
choices does not clear the explanation or evidence. Marking the answer correct
records Not a failure and clears active failure causes, preserving older
six-category history.

The UI does not automatically assign a stage or error. Original corpus scope,
indexed chunk boundaries, and retrieval candidates are not provided by the
current annotation data, so use **Insufficient evidence** when those traces are
needed to establish the cause. **Outside taxonomy** and **Insufficient evidence**
are exclusive alternatives to the 16 error types. Uncertain correctness must be
reported separately from binary correct/incorrect labels in agreement or accuracy
calculations; it is never automatically converted to incorrect.

All chosen values are stored in the canonical `failure_types` array. Earlier
`failure_type` strings containing an E-code or extra outcome load as one-item
lists. Historical six-category labels are preserved in `legacy_failure_types`,
shown as earlier labels, and are never guessed into an E1–E16 category. Original
saved files are not rewritten merely by loading them. Existing review marks,
notes, gold checks, and citations are preserved. Old categories alone do not
count toward the new taxonomy's **Failure labels** completion; select a new error
or alternative outcome to label the first incorrect turn. JSON includes the complete array;
CSV stores it as a JSON-encoded cell. Both formats also include
`failure_taxonomy: "ragec-e1-e16-2026"` and the historical `legacy_failure_types`
array (JSON-encoded in CSV). The legacy `failure_type` field contains a
value only when exactly one choice is selected; it stays empty for multiple
choices. No primary cause is inferred from selection order. Autosave, offline
backup, annotator switching, and imports preserve the complete selection.

The separate **Gold answer check** records whether the reference is supported,
questionable, or appears incorrect, with an explanation in `gold_notes`. This
assessment (`gold_assessment`) does not change the RAG-answer label, saved gold,
or judge scores. Both fields round-trip through JSON and CSV exports/imports.

Select an exact quote in an answer or passage and click **Cite selection** or
**Cite passage / selection** to attach it. Without a selection, the complete text
is attached. Citations retain their source, passage locator, and quote in the new
`evidence` export field (a JSON array; JSON-encoded in CSV). Existing annotation
fields and historical score bands are preserved. Export filenames include the
annotator, such as `annotations_<run>_PS.json`. Older JSON exports can still be
imported: records tagged PS/KH/WN go to their own profiles, and records without an
annotator go to the selected profile. Unmatched turns or unknown annotator names
are skipped and reported. Matching imports replace that profile's annotation for
the imported turn.

**Reviewed** stores an independent boolean `review_complete` in autosave,
JSON, and CSV. It can be checked or cleared without changing correctness or failure
causes. For older annotations without this flag, a complete correctness/failure
decision still counts as reviewed; an explicit checkbox choice overrides that
default. A complete decision means Correct with no conflicting cause, or Incorrect
with one or more compatible causes/alternative outcomes. Evidence citations and
notes remain optional. **Unreviewed only** and **Next unreviewed** use turn-review
status, independently of conversation label completion. Export JSON regularly.

## Files

- `annotation_server.py`: live run picker, page summaries/cache, corpus-search routing, and save endpoints.
- `annotation_store.py`: validated, atomic per-annotator storage.
- `corpus_store.py`: pinned IBM corpus import, provenance, SQLite FTS5 search, archive fallback search, and shared search terms/stop words.
- `make_annotation.py`: combines run results and evidence into a review page.
- `templates/annotation_template.html`: HTML, CSS, and browser annotation logic.
- `tests/test_annotation.py`, `tests/test_annotation_store.py`, `tests/test_annotation_live.py`, `tests/test_corpus_store.py`: offline UI, progressive loading, highlighting and evidence order, corpus imports, HTTP, and persistence checks.

Live page-summary helpers stay in `annotation_server.py`; all corpus search is
consolidated in `corpus_store.py`. The static generator remains usable independently.
Keep `annotation_store.py` separate for validated atomic writes, and keep the HTML
template separate so the live server and static generator share one interface.
Judge results come from `judge_run/judge_mtrag.py`; the review server does not call
the judge. Keep annotations under each run's
`annotations/` directory and retain distributed HTML snapshots. Generated pages
and Python caches are ignored by Git; caches can be deleted without losing work.

## Offline checks

From the repository root:

```bash
python3 -B -m unittest discover -s annotate_server -p 'test_*.py' -v
```

Checks use temporary run folders and make no judge API calls. They cover evidence,
score boundaries, safe embedding, separate PS/KH/WN files, HTTP validation, and
preservation of saved judge outputs. The original browser workflows run when Chrome or Edge
is installed; the progressive-loading workflow uses Firefox. Unavailable browser
checks are skipped. Firefox checks use an isolated temporary profile and verify
that delayed corpus results do not block annotation or saved reviewer data.
They also check collapsed judge assessments across turns and reviewer profiles.
If a proxy intercepts local HTTP requests, set `NO_PROXY=127.0.0.1,localhost` and
`no_proxy=127.0.0.1,localhost` before running the checks.

New exclusions are stored as `failure_types: ["excluded"]` and are omitted from the first-incorrect failure-label workload for that annotator. They remain saved and exported for auditing; exclude them from failure-type agreement calculations. Existing `insufficient_evidence` annotations retain their meaning and are not migrated.

Use **? Flag for review** for a confusing turn. The per-annotator boolean `flagged_for_review` is saved independently of review completion, failure labels, and exclusion. Flag-only turns are saved and exported. Question-mark badges identify flagged turns in the queue, and **? Flagged only** filters them. Click **? Flagged** again to remove the flag. JSON import/export and CSV export retain it.
Gold document cards offer a Supporting chunk / Full document dropdown. Install the
separate pinned IBM document-level source index with:

```bash
python annotate_server/source_documents.py --download
```

Source records are matched by exact document ID or passage-offset ID prefixes,
never by title. Missing source documents are explicitly marked unavailable.
This viewer does not alter annotation JSON exports or the saved gold chunks.
