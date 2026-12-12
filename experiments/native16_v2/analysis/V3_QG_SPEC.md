# Proposed V3 question generation contract

Design only: not integrated into V2, not a new prediction set, no paid execution.
Retain at least one accepted answered material probe, maximum six, the same
native backends, immutable original inputs, historical B0 and human annotations.

## Step 1: resolve intent with answer text withheld

Inputs: original user query, preceding conversation with roles and turn numbers.
Do not provide Gold, reference failure labels, evaluator reference passages,
the current failed answer, or its retrieved context to the intent extractor.
An earlier assistant turn can anchor a list/referent as discourse evidence;
its claims are not thereby verified factual support.

Suggested instruction:

```text
Extract the information need from the latest user turn and dialogue structure.
Determine whether it is a new request, continuation, or acknowledgment.
Preserve exact named concepts, measures, timeframes and requested relations.
For a reference such as "last option", quote the candidate antecedent and its
list scope from the actual prior turn. Record competing candidates when needed.
Do not invent scope from a later answer, retrieved passage or evaluator reference.
Each essential requirement must link to exact user text; necessary supporting
facts must explain their dependency on such a requirement. Do not create an
exhaustive list of requirements for an open-ended examples request.
```

Minimal shared record:

```json
{
  "query_role": "continuation",
  "resolved_request": "description with unresolved scope kept explicit",
  "anchors": [
    {"id": "A1", "source": "original_question", "turn": null,
     "role": "user", "quote": "exact user substring"}
  ],
  "requirements": [
    {"id": "R1", "kind": "user_requirement", "anchor_ids": ["A1"],
     "requested_relation": "requested fact or operation",
     "protected_names": [], "constraints": [], "essential": true}
  ],
  "referents": [],
  "ambiguities": []
}
```

Validation checks actual quote membership and role/source identity. This proves
provenance, not semantic correctness. Semantic review must still verify that the
requirement follows from the quote and that resolving ambiguity is warranted.
Do not permit the current failed answer as a user-intent anchor.

## Step 2: map coverage of the original answer and input

Now reveal the failed answer and actual original context/history. For each R-ID
record separately:

- What the original answer actually answers, with exact answer quotes.
- Requested versus answered entity/relation/operation/timeframe.
- `answered`, `partly_answered`, `omitted`, `different_target`, or `uncertain`.
- Exact original support, valid supported deductions and any missing premises.
- Whether the aspect is essential or optional; broad prompts do not make every
  detail in the retrieved passages mandatory.
- Additional answer-only claims in a separate collection. Their existence never
  converts them into required aspects for E9.

For a named metric retain its full name, rather than expanding it into generic
metrics. For an acknowledgment preserve the relevant dialogue goal without
inventing a new factual question from the acknowledgment word itself.

## Step 3: select one material probe

Choose the unresolved core requirement first. Use a contrastive factual probe
when entity/relation binding is in dispute. Use an omitted-supported-fact probe
when original input can supply a necessary aspect. After a failed broad probe,
one decomposition may seek necessary premises rather than repeat the wording.
Do not ask native RAG to decide which E-label is present or what the user meant.
Interpret dialogue locally, then ask a self-contained factual question.

Each candidate carries local metadata (not added as an answer hint to RAG):

```json
{
  "target_requirement_id": "R1",
  "probe_kind": "core_fact",
  "question": "one neutral, self-contained factual question",
  "category": "missing_information_questions",
  "dependency_reason": "how the possible findings advance R1",
  "competing_targets": [],
  "original_support_refs": [],
  "investigation_status": "not_investigated"
}
```

`probe_kind` may also be `contrastive_binding`, `supported_omission`,
`necessary_decomposition`, or `material_claim_check`. These are planner goals,
not predetermined E-labels. One contrastive factual relation is not a license
to bundle several unrelated requests into a single question.

Reviewer must reject supported incidental facts as low priority when the core
named concept/relation is still untouched. A material, independently serious
answer claim may be checked afterward; it does not acquire user-required status.

Examples derived from observed failure patterns, not answer templates:

| Pattern | Better target |
| --- | --- |
| Exact metric name lost | `In the analytics documentation, what does the metric named "weak understanding" measure?` |
| Vehicle-class substitution | `Under the New York rules, to which vehicle type does the boating safety certificate requirement apply?` |
| Whole answer replaced by an unrelated number | Ask the missing endpoint/request mechanism already identified as essential, then compare coverage against original support |
| Ambiguous list reference | Resolve the earlier options list locally with quoted scope before choosing the factual follow-up; retain uncertainty if competing scopes remain |

The first example does not inject a product name found only in Gold. The second
tests binding, with no expected answer embedded in the question.

## Step 4: repair without losing the target

Return structured rejection types: `category_only`, `wording`, `unsupported_premise`,
`duplicate_target`, `off_intent`, `missing_scope`. Category/wording repairs should
preserve `target_requirement_id` and the material factual target. Off-intent
candidates return to the requirement map. Duplicates consume no question budget.
Retain bounded retries and explicit failure/partial outcomes.

## Step 5: close coverage and hand off the same map

After each native response, mark the aspect investigated, resolved, or unresolved
with evidence and limits. A native abstention or unsupported response can leave
the aspect investigated but unresolved; a nonempty answer is not verification.

Keep separate:

```text
original_support: exact original generator context/history
fresh_evidence: saved passages/answer from the new probe, with probe ID
```

Fresh evidence may investigate whether a fact is true. It does not prove that
the original generator received it, so it cannot alone establish E12 or E13.
An E14 check compares the resolved requested need with the answered need using
the original records; topical similarity is insufficient to conclude alignment.

Send this same map, anchors and coverage findings to the failure classifier.
Validate requirement origins before freezing answerability. A substantive E14
uncertainty or a conflict between the anchored intent and generation checklist
must be eligible for bounded review, rather than being silently treated as a
completed no-defect check. No fixed number of E14/E12 probes or labels is required.

Stop after the minimum when all material aspects are covered or no distinct
evidence-seeking approach remains. Record unresolved aspects and the reason;
do not spend the remaining budget verifying increasingly incidental claims.

## Integration fixes outside QG

- Normalize the explicit `answer_reference_for_behavior_only` alias to the
  existing answer catalog record, or publish one unambiguous unified catalog.
  Never guess unknown IDs or alter quotes.
- Ground E9 aspects in user requirements, not answer headings. Distinguish
  generator-context answerability from corpus answerability and declare which
  taxonomy governs labels.
- Preserve V2 numeric document diagnostics separately from semantic E8
  attribution; do not tune the top-K threshold to these cases.
- Keep E12's sufficient-original-support condition. Decide in an explicit policy
  revision whether total omission/unnecessary refusal belongs to E12; do not
  silently broaden the definition to reproduce Gold labels such as `1862.`.

## Validation before another paid experiment

Use synthetic scenarios covering continuation/acknowledgment, exact named
concepts, nested-list referents, wrong entity bindings, supported omissions,
appropriate abstentions, fully wrong answers, open-ended requests and optional
unsupported background. Verify the data contract and evidence origins with fake
callbacks. Then evaluate QG-only, classifier-only, policy-aligned and combined
conditions separately on a held-out set, retaining all old artifacts and scores.
