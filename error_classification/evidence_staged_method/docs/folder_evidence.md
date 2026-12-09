# evidence

Prepare evidence, build citation catalogs, and trace source availability.

- `assessment.py`: Evidence catalog and generation-check consistency.
- `availability.py`: Exact evidence-span availability across pipeline stages.
- `preparation.py`: Convert a dataset record into the engine evidence contract.

- `retrieval.py`: separately assess essential answer evidence in initial chunks
  for E4, with source support, complete-retrieval absence checks, equivalent
  evidence, reasons and a bounded repair. Semantic accuracy remains model judged.

`fact_map.py` separates essential source-fact selection from stage tracing. Source
mapping does not receive the RAG answer or retrieval results. Short exact answer
spans are checked in Python against actual indexed/retrieved/generator text. Exact
presence overrides a model's incorrect absence claim. Equivalent semantic matches
must cite the actual matching stage, with a short exact quote. The mapping and
trace still depend on model judgments; occurrence validation is not semantic truth.

- `answer_provenance.py`: Separate atomic answer-to-source mapping before label
  selection. Sees the existing RAG answer and actual generator context/history,
  without gold answers or failure labels. Selects existing passage IDs; Python
  resolves their original text and chunk references without model quote copying.
  Saves exact answer spans and supporting or contradicting passages. Handles
  capitalization-only differences with a casefold fallback and restores the
  exact original answer text and offsets. Exact matches take precedence; other
  wording and punctuation differences still fail validation. Checks for
  skipped negative assertions and date/number occurrences, although full semantic
  decomposition remains model judged. A no-source claim requires complete input inspection;
  missing logs leave it unresolved. A later judgment assesses application and
  relevance without rewriting the source mapping. It can supplement the first
  proposal with counterevidence selected from existing generator passages; both
  the original proposal and additional evidence remain visible in the audit.
  When a misuse judgment selects shared fact IDs, their exact observed generator
  citations also supply counterevidence. Gold/source/index-only citations never
  substitute for actual generator evidence.
  Source-mapping claim and summary reasons are optional: an empty explanation
  does not invalidate otherwise valid source records. Answer spans, actual source
  citations, absence checks and downstream misapplication judgments remain required.
- `generation_claims.py`: Validates exact evaluated-answer claims against actual
  generator input, derives E10/E13/E14 from explicit source/application/relevance
  relations, and permits E12
  only for distinct essential omissions whose supporting facts reached generation.

- `gold_support.py`: Offline annotated gold-chunk recall diagnostic. Computes
  target/retrieved/missing IDs without deciding E4. `gold_chunk_recall()` keeps
  those counts separate from essential-fact coverage. The historical strict
  calculation remains readable for archived compatibility, but current E4
  validation rejects it as a classification assessment. These annotations never
  become follow-up question-generator inputs.
