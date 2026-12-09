# Opt-in E5/E6 relevance experiment

The existing retrieval-stage request can use an additional reasoning contract:

```python
StagedFailureClassifier(runner, e5_e6_semantics=True)
```

The standard runner also accepts `--e5-e6-semantics`; YAML accepts
`e5_e6_semantics: true` with `engine: staged`. The default is false. No shipped
configuration has been enabled.

The experiment asks the model to distinguish substantive relevance from complete
answer coverage, demonstrate affirmative bindings for any E6 mismatch, and
justify E5/E6 coexistence separately. Its response schema adds relevance and
mismatch analyses, retained in `e5_e6_assessment` when enabled. Existing checks,
failure definitions, citations, candidate admission and primary selection are
unchanged. Structural/schema validity does not independently prove semantics.

The same retrieval assessment replaces the original call. There is no second
routine evaluator, no forced exclusion between labels and no automatic conversion
of E5/E6 into E4. The existing one-repair maximum remains. More detailed prompts
and responses can increase tokens despite an unchanged initial call count.

Controlled evaluation uses three saved Luna cases plus six synthetic controls:
`result/error_classification/e5_e6_semantics_pilot9_20261115/`. Preparation,
freezing and live execution are isolated in
`experiments/run_retrieval_semantics_pilot.py`.
