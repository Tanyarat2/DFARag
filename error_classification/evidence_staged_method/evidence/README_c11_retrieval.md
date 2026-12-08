# C11 retrieval evidence experiment

C11 is a revision name, not eleven votes. It adds an opt-in E5/E6 evidence contract
to the existing retrieval assessment. The original E1–E16 strings, essential E4
policy, generation decisions, primary gates and voting algorithms are unchanged.

The stable path still runs by default. `StagedFailureClassifier(runner,
c11_retrieval=True)` or CLI `--c11-retrieval` replaces the one retrieval call with
the C11 prompt/schema and validates the returned proofs. It does not add another
routine LLM evaluator. It cannot be combined with `e5_e6_semantics`; it applies to
the staged B0 classifier only. B1/B2 legacy diagnostic experiments are unchanged.

For E5, the proof accounts for every saved initial retrieved passage, distinguishes
useful/incomplete evidence from poor relevance, and explains a material relevance
effect. Coverage gaps and isolated distraction alone do not establish E5. There
is no numerical relevance threshold. For E6, the proof gives literal question and
retrieval quotations, a surface match, two bindings, their semantic dimension,
and the importance of a demonstrated difference. An absent binding is not a
different binding. Valid paraphrases of the binding are allowed. Independent
mechanisms are required for coexisting E5/E6. An invalid optional mismatch does not
erase a separate valid mismatch.

Each check retains its proposed status and evidence plus `support_state`:

- `supported`: model-supported proof passes the evidence/consistency contract.
- `unsupported`: this proposed basis does not establish the failure; this does
  **not** mean exhaustive human-verified absence of that label for the case.
- `unknown`: proof, scope, materiality or binding is not established.

`semantic_correctness_verified` remains false. Structured explanations and valid
quotes do not independently prove semantics. A model can still judge relevance,
identity or materiality incorrectly. The proof makes that judgment reviewable.

The validator reconstructs the contract from its raw response and actual case
evidence before accepting E5/E6, including when a primary ballot proposes the
label. New proof records, limitations and unassessed causal contribution are
preserved in candidate mechanisms and `c11_retrieval_assessment`. Failure
existence remains distinct from primary attribution. Secondary labels survive
primary selection under the existing rules. Sole accepted labels still use the
user's automatic main assignment, explicitly without counterfactual certainty.

The CLI flag changes retrieval detection/admission only: it retains the configured
primary selector. The standard dataset CLI uses its existing free-form selector;
it does not silently enable C10 voting. For a C10-versus-C11 experiment, use the
same C10 selector adapter and ten-vote settings for both arms, as exercised by the
mocked integration test. No live C11 voting run has been performed or enabled.

Legacy C10 replies lack these proof fields. Do not migrate them as if they were
C11 predictions: positive legacy findings become unknown under a proof audit,
including genuine drift. This is evidence-format incompatibility, not measured
precision improvement. Existing saved predictions remain untouched.

Run the offline audit from the project root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venvs/ragchecker-official/bin/python \
  -m experiments.audit_c11_saved
```

Results, exact prompt additions, source diff, baseline snapshot, tests and the
five-case evidence audit are in
`result/error_classification/c11_retrieval_evidence_20261117/`.

Research boundary: the existing staged classifier uses gold answers/reference
documents for offline essential-aspect and evidence assessment. This is
oracle-assisted failure analysis, not gold-blind diagnostic inference. Static and
dynamic question generation remain separate and gold-blind; C11 neither supplies
them with these records nor enables staged B1/B2 experiments. Inherited E-labels,
review verdicts and suggested alternatives are offline evaluation inputs only.
