# prompts

Construct classification and review prompts.

- `constructor.py`: Initial classification and review prompt builders.
- `stage_schemas.py`: Strict shapes for shared facts, stage checks, atomic answer
  provenance, generation application/relevance judgments, and final primary
  selection restricted to eligible findings or null. Judgment claim IDs refer
  to the frozen source map; this step cannot rewrite sources or directly nominate E14.
  It may add counterevidence by selecting existing generator passage IDs, allowing
  an independently demonstrated contradiction to resolve a source-mapping miss.

Staged prompt text is built in `evidence/fact_map.py`,
`evidence/answer_provenance.py`, `pipeline/staged.py`, and
`pipeline/attribution.py`. `constructor.py` serves the legacy engine.
