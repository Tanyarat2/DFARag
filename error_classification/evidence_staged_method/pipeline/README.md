# pipeline

Run the full classifier and adapt dataset records.

- `classifier.py`: Main FailureClassifier orchestration.
- `record_classifier.py`: InputRecord adapter calling the same engine.
- `attribution.py`: Final causal-primary comparison across validated stage findings.

`staged.py` is the new shared-fact engine. It maps essential source facts, traces
those same facts through actual stages, then makes short independent chunking,
retrieval and generation assessments. Before generation judgments, a separate
step maps atomic RAG-answer claims to actual generator passages, without seeing
gold answers or labels. The next step judges correct application and question
relevance for those same claims: no source after complete inspection gives E10,
source misuse E13, and correctly applied facts answering a different need E14.
Supported answers and optional background do not receive these labels. Missing
source mapping leaves these judgments unresolved. E4 computes all-gold-support chunk coverage
when annotations exist (older prepared inputs use the fact trace); E7/E8 keep their
document thresholds. E9 uses only the trusted gold answer and existing RAG
response; source tracing does not decide E9. Neither a stage nor a label is forced. Each phase allows at most
one correction when `max_passes: 2`. `max_passes: 1` disables phase corrections.
The engine currently supports b0; select `engine: legacy` for b1/b2 diagnostics.

After label validation, exactly one accepted label becomes the main failure
automatically (`single_accepted_label_main_v1`), without a primary model request.
The count uses all independently accepted labels before export limits; separate
metric-only diagnostics and unresolved candidates do not add selected labels.
This is the user's main-selection policy, not an additional claim of causal proof.
It reuses the accepted evidence and preserves other validation issues and the
answer-defect assessment. With multiple accepted labels, the staged engine
compares findings from all four stages. It may return null without removing
independent labels or replacing that decision with the generation proposal/E9.
E7/E8 metrics remain diagnostics unless a separate causal assessment links an
essential answer fact to a document affected by that threshold and traces its
loss between retrieval and generator input. Exact citations and existing stage
prerequisites are checked; semantic causality remains model judged.

The comparison adds one request when needed, with at most one correction:
normally seven staged requests, or eight when gold Unable to answer requires a
response-behavior check; at most sixteen with all phase corrections, excluding
transport retries. No primary request is made for a sole accepted label or when
there are no eligible findings.
`primary_selection`, `primary_selection_audit`, and `primary_selection_requests`
expose the final comparison; `generation_primary_proposal` retains the earlier
generation-only suggestion for audit.
`answer_source_map` and `generation_claim_assessment` retain the atomic sources
and subsequent judgments; `generation_source_requests` counts source-map calls.

E4 annotated chunk coverage can fail even when equivalent semantic evidence is
retrieved elsewhere. The one-label rule can assign it as main without implying
semantic answer loss. Selecting E4 in a multi-label causal comparison requires a mapped
essential fact present in the index but missing from retrieval and generator input.

The YAML and record adapter now select the staged multi-stage flow by default; the legacy engine is selectable. Early repeat tests show
fewer changing labels but persistent E13 and answer-evidence errors. Evaluation
reports and per-case review expectations are stored outside the package and are
never read by the classifier.
