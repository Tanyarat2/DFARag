# E9 dataset answerability and scoped response behavior

The shared mtRAG correction of 26 November 2026 uses
`metadata_first_abstention_v3` and response prompt `e9_question_scope_v3`.
It applies equally to the existing native base classifier with the shared E9
correctness fix (A, `multiturn=False`) and the enriched context-aware classifier
(C). A/C compares complete methods; it does not isolate history alone.

## Precedence and provenance

`--answerability-tasks` supplies explicit local official-format generation task
exports, independently of `--reference-tasks`. The latter still controls previous
reference recovery. Current-task metadata verification never adds previous gold
answers or any previous documents to A. It projects only requested current task
records and checks architecture/conversation/turn binding, domain/collection,
the complete preceding user-question prefix, current question/reference,
`Answerability`, source-file SHA256, source line and projected-record SHA256.
The proof stores source identities/hashes, not reference-dialogue text. Proofs
are reverified against the local files during assessment and final validation.
These checks establish consistency with supplied artifacts, not authentication.

Actual mtRAG values are `ANSWERABLE`, `UNANSWERABLE`, and `PARTIAL`. Original gold
text and metadata are retained. Verified metadata determines dataset answerability;
unanswerability never independently proves absence from an entire corpus.
An explicit answerable/sentinel contradiction or a detected positive factual-gold
signal conflicting with UNANSWERABLE leaves E9 unknown. The conflict detector is
conservative and incomplete: it does not establish substantive answer meaning
from an arbitrary nonempty string. Undetected semantic annotation conflicts
remain possible. No extra semantic model stage or expanding phrase table is used
as the primary answerability mechanism.

Missing metadata is distinct from explicit ANSWERABLE. Invalid/unverified metadata
does not become trusted because a caller supplies `verified=true`. When metadata
is missing, the exact documented `Unable to answer` sentinel remains usable;
other unfamiliar mtRAG wording is unknown. Invalid or conflicting provenance
fails closed. `PARTIAL` is represented as partially_answerable, with whole-question
E9 unknown until an independently approved aspect-level policy exists. There is
no automatic E9 assignment from metadata, ambiguity or missing selected evidence.

Legacy single-turn sentinel-convention datasets retain policy
`gold_answer_abstention_v2`, the answer-only prompt, valid cache keys and historical
assessment output schema. This implicit legacy API contract is intended only for
datasets using that documented convention; it is not a semantic gold classifier
for arbitrary datasets. mtRAG cannot fall into this answerable-by-non-sentinel branch.

## Existing behavior assessment call

Verified UNANSWERABLE enables the existing E9 call (one attempt plus at most one
correction, 2,000 output tokens each). It receives the original question, recorded
preceding dialogue and separately listed actual generator-visible history. A uses
its native dialogue context, with no new resolver, recovered references or MT
safeguards. C may also use its existing resolved intent. The E9 packet does not
copy reference-only answers, current gold, documents, dataset answerability values,
human annotations/votes/explanations or future turns. Historical statements are
context for intent and never automatically verified facts.

The existing response_behavior enum remains. Additive mtRAG fields describe
`response_relation`, `limitation_adequacy`, `scope_reason` and `retraction_quote`.
Appropriate clarification uses abstained plus relation=clarification. Adequately
separated supplementary information may be partial_with_limitation. A definitive
answer can acknowledge a caveat that remains inadequate. Qualified or effectively
retracted assertions may avoid E9. Mixed entity scope or uncertain caveat effect
remains unknown. Presence of Yes/However/a limitation alone decides none of these.
Exact assertion/limitation/retraction quotes and concrete scope explanations are
required. Existing English lexical guards reject plain factual sentences presented
as limitations/retractions; they do not prove semantic adequacy. Non-English or
unrecognized response formulations may remain unknown and need separate review.

## Validation and cache behavior

`finalize_assessment`, `assessment_errors`, `derive_e9` and the authoritative
generation-consistency validator consume one effective answerability basis.
mtRAG records bind policy, raw metadata, provenance, original gold/answer and
model-facing question context; a legacy v2 derived record cannot validate them.
No unrelated label definitions or validator methods change. E9 can coexist with
independently established E10/E13/E14; it implies none of them.

Raw response caches still use exact model/stage/prompt/schema/connection keys and
the current output validator. Changed question context or prompt version changes
the E9 key. Identical behavior prompts may legitimately reuse raw behavior replies
across answerability metadata changes: dataset status is not a behavior-model
input. The derived assessment and final E9 decision are always recomputed and
reverified with current metadata and policy. Old final result dictionaries are
removed from classifier input and never short-circuit classification.

Recovery checks now include answerability metadata/provenance/domain. Per-claim
checkpoints include the prepared case and current validators; E9 does not require
deleting reusable unrelated raw responses. Fresh versioned A/C output leaves and
manifest-specific cache salts isolate the correction. Historical caches/manifests
are never overwritten or globally deleted. External tools opening historical
prediction files must treat them as historical; the classifier cannot relabel
files that another program reads without executing current validation.

## Operational limits compared with the paper

[Section 4.4](https://arxiv.org/html/2510.13975v2#S4.SS4) describes an incorrect
answer when abstention is appropriate, including unavailable corpus information
or an ambiguous query. This correction preserves the narrower local operational
rule: dataset/reference unanswerability enables behavior assessment; ambiguity
does not independently trigger E9, selected-context insufficiency is not corpus
absence, and the existing policy does not require separate proof of falsity.
Any independent ambiguity trigger or changed incorrectness criterion is a future
policy decision requiring approval, not part of this correction.

Synthetic tests verify control flow, provenance, contracts and cache safety.
They do not establish model interpretation accuracy. The three identified
development responses have no hard-coded final E9 label; fresh semantics remains
untested until separately authorized classification. Human consensus stays frozen
and evaluation-only. The review export still does not independently establish
which history the human annotators saw.
