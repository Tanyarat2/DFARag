# reporting

Build results and save predictions/audits.

- `report.py`: Separate model proposals, validation and final attribution.
- `result.py`: ClassificationResult data model.
- `storage.py`: Atomic result JSON writing.

Each new prediction includes `failure_explanations`: the diagnosis reason,
selected status, exact evidence, origin and separate validation notes for assessed
labels. Computed E9 includes per-aspect reasons and the asserted answer. An
unresolved E9 includes its blocking validation errors. `pipeline_explanations`
explains E4 using essential answer evidence and E7/E8 using document thresholds without asserting causality.
The pilot also writes `failure_explanations.md` for human review.

- `stage_selection.py`: Groups all independently supported stage findings,
  preserving primary attribution and pipeline-diagnostic provenance separately.
