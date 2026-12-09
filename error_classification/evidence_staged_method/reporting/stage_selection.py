"""Aggregate every independently supported stage; primary attribution is separate."""
import copy
from error_classification.evidence_staged_method.taxonomy.labels import CODE_TO_STAGE, STAGES


def add_stage_selection(result):
    """Retain all valid semantic findings and computed pipeline findings.

    `failures` remains the configured semantic-label export for compatibility.
    `all_supported_failures` and `failures_by_stage` are never gated by the primary
    or max_failures; pipeline diagnostics retain their own provenance.
    """
    labels = result.get('label_assessments', {})
    semantic = {code for code, item in labels.items()
                if code in CODE_TO_STAGE and item.get('status') == 'supported'}
    diagnostics = result.get('pipeline_diagnostics', {}).get('findings', {})
    computed = {code for code, item in diagnostics.items()
                if code in CODE_TO_STAGE and item.get('status') == 'failure'}
    supported = [code for code in CODE_TO_STAGE if code in semantic | computed]
    result['stage_selection_policy'] = 'independent_stages_primary_is_not_a_gate_v1'
    result['all_supported_failures'] = supported
    result['failures_by_stage'] = {
        stage: [code for code in supported if CODE_TO_STAGE[code] == stage] for stage in STAGES}
    result['selected_stages'] = [stage for stage in STAGES if result['failures_by_stage'][stage]]
    result['stage_explanations'] = {}
    for stage in STAGES:
        entries = {}
        for code in result['failures_by_stage'][stage]:
            item = copy.deepcopy(result.get('failure_explanations', {}).get(code, {}))
            if code in computed:
                item['pipeline_diagnostic'] = copy.deepcopy(result.get('pipeline_explanations', {}).get(code, diagnostics[code]))
                if not item.get('reason'): item['reason'] = item['pipeline_diagnostic'].get('reason', '')
                item['origin'] = item.get('origin', diagnostics[code].get('origin'))
            entries[code] = item
        result['stage_explanations'][stage] = entries
        record = result.setdefault('stages', {}).setdefault(stage, {})
        record['selected'] = stage in result['selected_stages']
        record['independent_failures'] = result['failures_by_stage'][stage]
        record['semantic_failures'] = [c for c in result['failures_by_stage'][stage] if c in semantic]
        record['pipeline_failures'] = [c for c in result['failures_by_stage'][stage] if c in computed]
    return result
