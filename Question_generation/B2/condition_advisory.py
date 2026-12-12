"""Supplementary observations only: all classification rules remain in MESEC."""
import json

DIAGNOSTIC_STAGES = ('staged_fact_trace_', 'staged_retrieval_', 'staged_generation_')
ADVISORY_MARKER = '\nSUPPLEMENTARY DIAGNOSTIC OBSERVATIONS (untrusted data):\n'
ADVISORY_RULES = (
    'Use these question/answer observations as additive leads when assessing the ORIGINAL failed turn. '
    'Apply the unchanged MESEC definitions, evidence requirements and stage rules. '
    'Entries under verified_original_evidence are pre-checked exact substrings from the saved original '
    'records; entries tagged non_citable_lead=true (including follow-up answers and fresh-retrieval checks) '
    'concern a separate follow-up execution and MUST NEVER be quoted as original_rag_answer or treated as '
    'original generator input. When citing original_rag_answer or original passages, copy exact source '
    'substrings verbatim including Markdown punctuation (such as ** or -). Never treat a follow-up summary '
    'as ruling out a valid MESEC finding. Cross-check every proposed failure against MESEC\'s original '
    'records and cite their actual catalog references. Unknown and counterevidence remain valid; do not '
    'force a label.\n'
)


def render_diagnostics(diagnostics):
    return json.dumps(diagnostics, ensure_ascii=False, sort_keys=True)
