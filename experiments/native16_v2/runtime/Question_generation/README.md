# Question generation

B2 is separated from failure classification in [`B2/`](B2/README.md).

```text
Question_generation/
  B2/
    dynamic_followup_q.py       Adaptive planning, question review, probe loop, CLI
    diagnostic_verification.py Evidence checks for diagnostic answers
    dragonball_rag_adapter.py  Optional default Dragonball backend
    inputs.py                  Read project JSON/JSONL and original selected context without labels or gold
    preview.py                 Review first questions without a RAG backend
    saved_context.py           Adaptive Q&A using frozen saved passages (no fresh retrieval)
    evidence_guided.py         Reference-assisted record diagnosis and final E1–E16 classification
    evidence_inputs.py         Original traces and evaluator references kept in separate scopes
    evidence_prompts.py        Uncertainty assessment, adaptive planning and scoped verification
    build_viewer.py            Side-by-side diagnostic HTML report
    __main__.py                python -m Question_generation.B2
```

From the repository root, install this package independently:

```powershell
python -m pip install ./Question_generation
python -m Question_generation.B2 --help
```

B1 and the separate six-category evaluator remain in
`failure_classification/questiongeneration/`. The E1–E16 classifier remains in
`failure_classification/errorclassification/`. The optional `B2.evidence_guided`
command runs that existing classifier after the diagnostic interview; older B2
commands retain their earlier behavior. See [the B2 workflow and commands](B2/README.md#reference-assisted-b2-diagnose-the-original-failure).
Older B2 module paths forward to this package for compatibility.
