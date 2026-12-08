# answerability

- `assessor.py`: E9 from the trusted gold answer and evaluated RAG answer only.
- `generator_input.py`: Actual generator-input sufficiency validation used by the
  staged generation assessment. It does not assign E9.

E9 requires gold `Unable to answer` plus a substantive RAG answer without an
appropriate acknowledgment of insufficient information. Gold containing an answer
means no E9, regardless of source/index/retrieval/context coverage. Missing gold
or unresolved behavior means unknown. Case, whitespace and terminal punctuation
variations of the unanswerable annotation are normalized.

Answerable gold needs no model request. Unanswerable gold triggers a response-
behavior request with only RAG answer text, at temperature 0, with at most one
correction. Python has already read the gold annotation; excluding it from the
behavior prompt prevents mistaking gold abstention for RAG abstention. Exact
assertion/limitation quotes are validated. A claimed limitation must express
inability or missing information; a factual sentence cannot be a limitation quote.
Negative factual
claims (no/zero/none) count as answering. Generic caveats do not excuse definitive
assertions. Python derives E9; later prompts cannot override the frozen decision.

Saved E9 records carry `scope: gold_reference` and `policy: gold_answer_abstention_v2`.
Gold/RAG citations justify E9; actual generator evidence still justifies E10–E16.
This trusts the gold annotation and does not independently verify source answerability.
