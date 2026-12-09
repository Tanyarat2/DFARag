"""Opt-in E5/E6 reasoning contract. Taxonomy and admission rules are unchanged."""
import copy
from .stage_schemas import array, enum, nullable, obj, ref, string

POLICY = 'retrieval_relevance_vs_coverage_v1'
INSTRUCTIONS = '''
EXPERIMENTAL E5/E6 EVIDENCE REASONING
Apply the unchanged definitions above, without assuming either failure exists.
Separate two questions: (a) does the retrieved text substantively address the
requested information need? (b) does it supply every required answer detail?
Missing coverage is not itself low relevance or semantic drift. The supplied
essential map and trace are fallible proposals, not independent semantic proof.
Inspect the actual retrieved passages and the question, including its entity,
event, relationship, timeframe, quantity and unit. Do not add optional gold details.

E5: assess substantive relevance of the retrieved SET, not just whether the exact
answer can be extracted. Directly relevant but incomplete passages can still have
high substantive relevance. Identify what each cited passage establishes and why
the set is only loosely related if proposing E5. A missing date, number, component,
or adjacent chunk alone does not prove E5. One distracting passage alone does not
establish set-level low relevance; discuss the useful evidence as well. There is
no fixed numeric relevance threshold. Do not infer a retrieval defect solely from
an unanswerable question or the absence of the answer in the saved reference.
Return relevance_analysis with set_relevance, answer_coverage, and explanation
why the relevance judgment is distinct from incomplete coverage. Coverage gaps
may be relevant to a separate E4 assessment; do not classify or change E4 here.

E6: require a concrete demonstrated mismatch in entity, event, relationship,
timeframe, or information_need: state the question's requested binding, the
different binding actually established by the passage, and explain the surface
keyword/topic overlap and semantic difference. A passage that merely omits a
qualifier, date, value or requested detail does not establish a DIFFERENT binding.
Use an empty mismatches list when no concrete drift is demonstrated. Ambiguous
identity, unresolved dates and missing records warrant unknown, not invented
mismatches. A demonstrable different quantity/unit relationship can be described
under relationship or information_need, without treating missing values as drift.
For each mismatch select its actual retrieved evidence_ref and explain its text.

E5 and E6 may coexist. If proposing both, give independent_basis explaining the
distinct set-level relevance problem and specific meaning mismatch; the same
passage may support both only with separately demonstrated mechanisms. Do not
duplicate one coverage-gap explanation under two labels. Neither fewer labels
nor agreement with an expected reference is an objective. All defect reasons
must explain how their own cited text demonstrates that mechanism. Valid IDs and
exact quotations alone are not semantic proof. Preserve unknown when the saved
evidence cannot distinguish incomplete coverage from weak relevance or drift.
'''


def response_schema(base, refs):
    result = copy.deepcopy(base)
    result['name'] = POLICY
    root = result['schema']
    checks = root['properties']['checks']['properties']
    checks['E5']['properties']['relevance_analysis'] = obj({
        'set_relevance': enum(['substantive', 'loosely_related', 'mixed', 'unresolved']),
        'answer_coverage': enum(['complete', 'incomplete', 'absent', 'unresolved']),
        'why_not_just_incomplete': string(),
    })
    checks['E6']['properties']['mismatch_analysis'] = obj({
        'mismatches': array(obj({
            'evidence_ref': ref(refs),
            'dimension': enum(['entity', 'event', 'relationship', 'timeframe', 'information_need']),
            'requested_binding': string(), 'passage_binding': string(), 'explanation': string(),
        })),
        'why_not_just_missing_detail': string(),
    })
    for check in checks.values():
        check['required'] = list(check['properties'])
    root['properties']['independent_basis'] = nullable()
    root['required'] = list(root['properties'])
    return result
