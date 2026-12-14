"""Hash-safe runtime adapter connecting B2 (and matched B0) to MESEC.

Nothing inside error_classification/evidence_staged_method/ is edited.
MESEC's runtime hooks are installed via error_classification.ESEC.multi_turn.run.install(),
and an additional read-only prompt hook appends verified B2 diagnostic evidence
ONLY when the case carries B2 probe observations or a 3-stage evidence ledger.
Matched B0 cases receive byte-identical MESEC prompts.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .inputs import iter_case_rows


ADAPTER_POLICY = 'mesec_b2_runtime_wrapper_v2'
RETRIEVAL_PROMPT_PREFIX = 'Assess ONLY retrieval.'
_FROZEN_HOOK: dict[str, Any] = {}


def load_mesec_case(failure_data_dir: Path, case_id: str) -> dict[str, Any]:
    """Load and validate one raw Failure_data record using MESEC's MTRAG builder."""
    from error_classification.evidence_staged_method.data.multiturn import (
        build_mtrag_case_input,
        validate_mtrag_case,
    )

    method = case_id.split(':', 1)[0]
    source_path = Path(failure_data_dir) / f'{method}.jsonl'
    if not source_path.is_file():
        raise FileNotFoundError(f'Missing Failure_data source file: {source_path}')
    row = next(
        (item for item in iter_case_rows(source_path) if item.get('case_id') == case_id),
        None,
    )
    if row is None:
        raise ValueError(f'Case {case_id!r} not found in {source_path}')
    case = build_mtrag_case_input(row)
    validate_mtrag_case(case)
    return case


def attach_b2_diagnostics(
    mesec_case: dict[str, Any],
    saved_case_input: dict[str, Any] | None,
    *,
    condition: str = 'b2',
) -> dict[str, Any]:
    """Attach B2 probes/ledger for condition='b2', or keep pure MESEC case for 'b0'."""
    if condition not in {'b0', 'b2'}:
        raise ValueError("condition must be 'b0' or 'b2'")
    case = copy.deepcopy(mesec_case)
    for key in ('probe_observations', 'diagnostic_evidence_ledger', 'subquestions'):
        case.pop(key, None)
    if condition == 'b0' or not isinstance(saved_case_input, dict):
        return case
    for key in ('subquestions', 'probe_observations', 'diagnostic_evidence_ledger'):
        if saved_case_input.get(key):
            case[key] = copy.deepcopy(saved_case_input[key])
    return case


def _compact_b2_packet(prompt: str, case: dict[str, Any]) -> dict[str, Any] | None:
    """Build a compact, stage-relevant B2 evidence packet without leaking gold/labels."""
    probes = case.get('probe_observations') or []
    ledger = case.get('diagnostic_evidence_ledger')
    if not probes and not isinstance(ledger, dict):
        return None

    is_retrieval = prompt.startswith(RETRIEVAL_PROMPT_PREFIX)
    compact_probes = []
    for probe in probes:
        if not isinstance(probe, dict):
            continue
        item: dict[str, Any] = {
            'probe_id': probe.get('probe_id'),
            'question': probe.get('question'),
            'answer': probe.get('answer'),
            'abstained': probe.get('abstained'),
            'fresh_retrieval': bool(probe.get('fresh_retrieval')),
            'frozen_result': probe.get('frozen_result'),
            'frozen_verification': probe.get('frozen_verification'),
            'retrieval_decision': probe.get('retrieval_decision'),
        }
        if probe.get('diagnostic_plan'):
            plan = probe['diagnostic_plan']
            item['target_facet'] = {
                k: plan[k] for k in ('issue_type', 'original_target', 'competing_hypotheses')
                if k in plan
            }
        if probe.get('verification'):
            item['verification'] = probe['verification']
        compact_probes.append(item)

    packet: dict[str, Any] = {
        'policy': ADAPTER_POLICY,
        'scope': 'retrieval' if is_retrieval else 'generation_and_facts',
        'probe_observations': compact_probes,
    }
    if isinstance(ledger, dict):
        stage_checks = ledger.get('stage_checks') or {}
        selected_stages = ('Retrieval',) if is_retrieval else ('Generation', 'Reranking', 'Retrieval')
        packet['diagnostic_evidence_ledger'] = {
            'facets': ledger.get('facets') or [],
            'probe_links': ledger.get('probe_links') or [],
            'stage_checks': {s: stage_checks[s] for s in selected_stages if s in stage_checks},
            'follow_up_trace_policy': ledger.get('follow_up_trace_policy') or {},
        }
    return packet


B2_STAGE_INSTRUCTIONS = (
    '\nB2 ADAPTIVE FOLLOW-UP DIAGNOSTICS (gold-blind leads; cross-check against original records):\n'
    'These verified follow-up Q&As and original 3-stage trace checks were collected without gold answers '
    'or human labels to distinguish competing explanations of the ORIGINAL failed turn. '
    'Treat these as proposed observations, including counterevidence and unresolved findings. '
    'For each investigated original claim, compare its anchor with the actual permitted input. '
    'Assess omissions only for required information; related partial evidence alone does not '
    'establish an inappropriate abstention. A follow-up evidence gap does not establish retrieval '
    'low relevance, semantic drift or a reranking loss. Those need independent original-stage evidence. '
    'A resolved follow-up does not clear other original claims. Preserve each independently '
    'supported original defect and apply the same MESEC criteria used without this supplement. '
    'Respect follow_up_only_behavior=true and follow_up_trace_policy.fresh_retrieval_used: never '
    'attribute a follow-up-only error or round-2 retrieval to the original turn. '
    'Every final failure judgment MUST still satisfy MESEC\'s exact original-record citation rules.\n'
)


def append_b2_multiturn_context(prompt: str, case: dict[str, Any]) -> str:
    """Wrap MESEC's append_multiturn_context; byte-identical when no B2 data is attached."""
    result = _FROZEN_HOOK['append_multiturn_context'](prompt, case)
    context = case.get('_classification_context') if isinstance(case, dict) else None
    if result == prompt or not isinstance(context, dict) or context.get('enabled') is not True:
        return result
    packet = _compact_b2_packet(prompt, case)
    if packet is None:
        return result
    return result + B2_STAGE_INSTRUCTIONS + json.dumps(packet, ensure_ascii=False)


def install_mesec_with_b2() -> None:
    """Install MESEC runtime rules and layer the read-only B2 prompt hook once."""
    from error_classification.ESEC.multi_turn import run as mesec_run
    from error_classification.evidence_staged_method.evidence import conversation_scope

    mesec_run.install()
    if _FROZEN_HOOK:
        return
    _FROZEN_HOOK['append_multiturn_context'] = conversation_scope.append_multiturn_context
    conversation_scope.append_multiturn_context = append_b2_multiturn_context


def classify_with_mesec(
    mesec_case: dict[str, Any],
    runner: Any,
    *,
    condition: str = 'b2',
    saved_case_input: dict[str, Any] | None = None,
    max_passes: int = 2,
    claim_batch_size: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run MESEC on one MTRAG case in matched 'b0' or 'b2' condition."""
    install_mesec_with_b2()
    from error_classification.evidence_staged_method.pipeline import staged

    prepared = attach_b2_diagnostics(mesec_case, saved_case_input, condition=condition)
    classifier = staged.StagedFailureClassifier(
        runner,
        max_passes=max_passes,
        max_failures=16,
        method='b0',
        multiturn=True,
        multiturn_claim_batch_size=claim_batch_size,
    )
    prediction, audit = classifier.classify(prepared)
    prediction = copy.deepcopy(prediction)
    prediction['classifier_engine'] = 'mesec'
    prediction['b2_condition'] = f'mesec_{condition}'
    prediction['b2_adapter_policy'] = ADAPTER_POLICY
    return prediction, audit


def predicted_labels(prediction: dict[str, Any]) -> set[str]:
    """Read final predicted E-codes consistently across both MESEC and legacy outputs."""
    final = prediction.get('final_detection')
    if isinstance(final, dict) and isinstance(final.get('failures'), list):
        return set(final['failures'])
    if isinstance(prediction.get('all_supported_failures'), list):
        return set(prediction['all_supported_failures'])
    codes = set(prediction.get('supported_failures') or [])
    codes.update(prediction.get('automatically_assigned_failures') or [])
    return codes
