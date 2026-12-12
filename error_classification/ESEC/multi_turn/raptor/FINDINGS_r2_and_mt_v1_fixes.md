# Raptor r2 audit and mt_v1 fixes (2026-12-08, offline only, no paid call)

## 1. Validation bug: "Assess every mapped claim_id exactly once" (10/20 turns)

- The message is misleading: luna judged every claim.
- Cause (audits of r2 + r2b): about 146 of about 190 claim-batch validation errors are one frozen rule, "Source relationship subject must name actual text in its selected generator context".
- The rule was built for Dragon Ball (company and person names). On fiqa, luna writes generic subjects: `you` (40), `US apple farmers`, `Greece`, `the buyer`, `paying cash`. If one subject is not verbatim in the passage:
  - the whole judgment fails;
  - the batch is repaired and fails again;
  - its claims end up unassessed (no E10/E13/E14 check at all).
- Fix: `multiturn_v1/claim_subjects.py`, switch `unverified_subject_to_null`.
  - An unverifiable subject is set to null, as the frozen prompt already says ("otherwise use null"). The original text is kept in `comparison.mt_v1_unverified_subjects`.
  - An entity misapplication still needs verified subjects, so the frozen rule still applies to it.
- Offline replay of the saved r2 luna replies (same replies, only validation re-run): subject errors 124 → 0; validated claims 460/600 → 574/600.
- What is left: 10 "relationships need supplied evidence", 10 "resolve counterevidence", 4 "off_question" and 2 "changed dimensions". These are real content problems; no change.

## 2. Multi-turn E5/E6 definitions (`retrieval_mt.py`, switch `retrieval_mt`)

- Uses the user's adaptation plus 3 agreed additions:
  - unanswerability alone is not E5/E6;
  - an unresolved need gives unknown;
  - a generator misreading correct passages is E13, not E6.
- "Not both E5 and E6 on the same evidence" is in the text only. Code does not force it: in r2 every E5 came with E6 (4/4), so this waits for human labels.

## 3. Rewrite check (in the classifier, `retrieval_mt.py`)

- Runs only when the case's rewrite source field is listed in `config.json` `retrieval_query_fields`, i.e. verified as the query retrieval used.
  - Raptor is verified 20/20: `retrieval_experiment.record.rewritten_query` equals `generation_trace.turn.rewritten_query`.
  - Before adding another RAG, verify its field first.
- Drift is recorded only when both hold:
  - (a) the query changes or drops the resolved need;
  - (b) the gold answer (or reference passages, if the gold is a refusal) supports the need, not the query.
- Drift supports E6 only if the retrieved passages follow the query's wrong need. The evidence is still the retrieved passages; validators are unchanged.
- Examples in the data:
  - "Should I only invest in mutual funds?" → rewrite asks the turn-before question;
  - "name a few gurus" → "Following an investment guru a good idea?";
  - "should I live in the US?" → "Can I live in the US?".

## 4. E10/E13 review of r2 (Claude, not human labels; no code change)

- E10 13/20 and E13 12/20. Patterns:
  1. **E10 fires on short generic advice phrases.** 62 E10 answer quotes, many of 2–8 words (`legal systems,`, `such as being made to a public charity,`). fiqa answers mix general finance knowledge with the 5 passages. Whether people count this as E10, as E11 or not at all is unknown, so wait for labels.
  2. **E13 "applied beyond the scope it supports"** (for example, a US-donation passage generalised to foreign charities, 258193…#5). This sits on the E10/E13 border.
  3. **E13 on an echoed user premise.** In 2b34f5…#2 the answer repeats the user's claim ("these countries are no longer in recession"), but E13 cites a passage about recession. This is likely a false E13: echoing the user is not misreading a passage. Candidate rule for later.
  4. **E9 turns also get E10** (3 turns). Allowed by the frozen overlap rule ("each with its own evidence"), but people may mark only E9.
- Decision: no E10/E13 change until human labels exist. These are the candidate rules to test then.

## Tests and status

- New tests: `multiturn_v1/tests/test_claim_subjects.py` (5) and `test_retrieval_mt.py` (5). All mt_v1 tests pass (31).
- The frozen multi-turn suite passes with the patches installed, except the 1 test that was already broken (an old mtRAG result file is missing).
- Prep-only Raptor run: OK. The manifest records all 4 policies.
- **Not run with a model yet.** The next step is a paid Raptor rerun (about $0.9) after the user says go.
