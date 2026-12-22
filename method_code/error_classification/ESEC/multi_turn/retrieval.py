"""MESEC retrieval stage (E5/E6): multi-turn E5/E6 definitions + recorded-retrieval-query (rewrite) check.

Multi-turn only. Nothing frozen is edited; install() swaps module attributes at runtime.

1. E5/E6 multi-turn definitions (user's adaptation, 2026-12-08) plus three additions agreed in chat:
   - a dataset-unanswerable request alone is not E5/E6;
   - an unresolved information need gives unknown, not E5/E6;
   - E6 is a retrieval defect; a generator that misreads correct passages is E13.
   The user's precedence rule is kept as text ("not both on the same evidence"); no code forces
   E5 and E6 to be exclusive (waiting for human labels, see CLAUDE.md).

2. Rewrite check (user decision 2026-12-08: in the classifier, so B0/B1/B2 all get it).
   Only when the dataset records the query that retrieval actually used (field allowlist in
   conf/MESEC.yaml, verified per RAG). Query drift is recorded only when BOTH hold:
   (a) the query changes/drops the resolved need (entity, topic, relation, constraint, correction), and
   (b) the gold/reference answer addresses the resolved need, not the query's different need.
   The classifier may read gold (the gold-free rule is for question generation only).
   Drift supports E6 only if the retrieved passages follow the query's different need; the cited
   evidence is still the retrieved passages (existing validators unchanged).
"""
import json
import sys

from error_classification.evidence_staged_method.taxonomy import labels
from error_classification.evidence_staged_method.evidence import conversation_scope
from error_classification.ESEC.multi_turn.prompts import E5_MT, E6_MT, QUERY_CHECK

POLICY = 'mt_v1_retrieval_e5_e6_query_check_v1'
RETRIEVAL_PROMPT_PREFIX = 'Assess ONLY retrieval.'

_FROZEN = {}
_CONFIG = {'retrieval_query_fields': ()}


def query_check_packet(case):
    """The recorded retrieval query + gold for the check, or None when the query is not verified."""
    text = case.get('rewritten_question')
    source = (case.get('pipeline_metadata') or {}).get('rewritten_question_source')
    if not isinstance(text, str) or not text.strip() or source not in _CONFIG['retrieval_query_fields']:
        return None
    context = case.get('_classification_context') or {}
    return {'recorded_retrieval_query': text, 'query_source_field': source,
            'original_question': case.get('original_question'),
            'resolved_information_need': (context.get('resolution') or {}).get('information_need'),
            'gold_answer': case.get('gold_answer')}


def append_multiturn_context(prompt, case):
    result = _FROZEN['append_multiturn_context'](prompt, case)
    context = case.get('_classification_context') if isinstance(case, dict) else None
    if result == prompt or not isinstance(context, dict) or context.get('enabled') is not True:
        return result   # single-turn path stays byte-identical
    if not prompt.startswith(RETRIEVAL_PROMPT_PREFIX):
        return result
    packet = query_check_packet(case)
    if packet is None:
        return result
    return result + QUERY_CHECK + json.dumps(packet, ensure_ascii=False)


def install(retrieval_query_fields=()):
    if _FROZEN:
        return
    current = labels.FAILURE_CATEGORIES
    new = []
    for c in current:
        if c.code == 'E5':
            c = type(c)(c.code, c.name, E5_MT, c.stage)
        elif c.code == 'E6':
            c = type(c)(c.code, c.name, E6_MT, c.stage)
        new.append(c)
    new = tuple(new)
    for module in list(sys.modules.values()):
        if getattr(module, 'FAILURE_CATEGORIES', None) is current:
            module.FAILURE_CATEGORIES = new
    _CONFIG['retrieval_query_fields'] = tuple(retrieval_query_fields)
    _FROZEN['append_multiturn_context'] = conversation_scope.append_multiturn_context
    conversation_scope.append_multiturn_context = append_multiturn_context


# ---- E4 document rule (user, 2026-12-08: the rule the mtRAG annotators used) ----
# E4 Missed Retrieval when initial retrieval found LESS THAN 50% of the gold (reference) documents.
# Exactly 50% or more = no E4. No gold document (e.g. unanswerable) = no E4. Unknown retrieval membership = unknown.
# It REPLACES the frozen fact-based E4 in the final labels (the frozen fact check still runs and is kept in
# `label_assessments['E4']['replaced_by']` for audit). Prompt texts are unchanged.
E4_POLICY = 'mesec_e4_retrieved_less_than_half_gold_documents_v1'
_FROZEN_E4 = {}


def e4_document_rule(case):
    from error_classification.evidence_staged_method.validation.validator import gold_document_coverage
    cov = gold_document_coverage(case)
    gold, found = cov['gold_document_ids'], cov['retrieved_gold_document_ids']
    if not gold:
        status = 'pass'
    elif cov['status'] == 'unknown':
        status = 'unknown'
    else:
        status = 'failure' if len(found) / len(gold) < 0.5 else 'pass'
    return {'status': status, 'origin': 'computed_document_membership', 'causal_attribution': False,
            'rule': E4_POLICY, 'gold_document_ids': gold, 'retrieved_gold_document_ids': found,
            'retrieved_fraction': (len(found) / len(gold)) if gold else None}


def pipeline_diagnostics(case, retrieval_assessment=None):
    result = _FROZEN_E4['pipeline_diagnostics'](case, retrieval_assessment)
    e4 = e4_document_rule(case)
    result['frozen_fact_based_e4'] = result['findings'].get('E4')
    result['findings']['E4'] = e4
    result['failures'] = [c for c in ('E4', 'E7', 'E8') if result['findings'].get(c, {}).get('status') == 'failure']
    result['e4_policy'] = E4_POLICY
    return result


def add_stage_selection(result):
    item = result.get('label_assessments', {}).get('E4')
    if isinstance(item, dict) and item.get('status') == 'supported':
        # The semantic (fact-based) E4 no longer decides the label; the document rule above does.
        item['replaced_by'] = E4_POLICY
        item['status'] = 'replaced_by_document_rule'
        result['supported_failures'] = [c for c in result.get('supported_failures', []) if c != 'E4']
    return _FROZEN_E4['add_stage_selection'](result)


def install_e4_document_rule():
    if _FROZEN_E4:
        return
    from error_classification.evidence_staged_method.pipeline import staged
    _FROZEN_E4['pipeline_diagnostics'] = staged.pipeline_diagnostics
    _FROZEN_E4['add_stage_selection'] = staged.add_stage_selection
    staged.pipeline_diagnostics = pipeline_diagnostics
    staged.add_stage_selection = add_stage_selection
