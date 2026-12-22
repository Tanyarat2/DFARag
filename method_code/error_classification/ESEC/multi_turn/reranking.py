"""MESEC reranking stage (E7/E8). Multi-turn only; nothing frozen is edited.

E8 Low Precision, professor rule (user, 2026-12-08):
  more than 50% of the distinct gold documents that initial retrieval found must be in the reranked top 3.
  E8 when (retrieved gold documents in top 3) / (retrieved gold documents) <= 0.5.
  Frozen SESEC rule: E8 when fewer than min(2, n) are in the top 3. Same for n <= 3; differs from n >= 4.

No E8 when E7 already explains it (user, 2026-12-08, option 2):
  if E7 fires and every retrieved gold document missing from the top 3 was dropped by reranking
  (none of them was forwarded at rank 4-5), the shortfall is E7 only. E8 stays when at least one
  retrieved gold document was forwarded but ranked below the top 3.
  Reason: on the Dragon Ball tuning cases the plain count rule fired E8 on 10 cases, 6 of them human E7.

In multi-turn the E7/E8 rule result is reported directly as a label (no main-label causal check;
that check only exists in single-turn main-label selection).
Everything else is the frozen metrics: E7, unknown handling, 'no retrieved gold -> not E8'.
"""
import math
import sys

from error_classification.evidence_staged_method.taxonomy import labels
from error_classification.evidence_staged_method.validation import validator
from error_classification.ESEC.multi_turn.prompts import E8_MT

POLICY = 'mesec_e8_prof_more_than_half_top3_no_e7_overlap_v2'
_FROZEN = {}


def prof_e8(retrieved_n, top_n):
    """E8 by the professor's rule: half or fewer of the retrieved gold documents are in the top 3."""
    if retrieved_n == 0:
        return False
    return not (top_n / retrieved_n > 0.5)


def explained_by_e7(metrics):
    """True when E7 fires and every retrieved gold document outside the top 3 was dropped by reranking."""
    if metrics.get('e7_failure') is not True:
        return False
    outside = set(metrics.get('retrieved_gold_document_ids') or []) - set(metrics.get('top_k_gold_document_ids') or [])
    return bool(outside) and outside <= set(metrics.get('lost_gold_document_ids') or [])


def reranking_document_metrics(case):
    metrics = _FROZEN['reranking_document_metrics'](case)
    metrics['rule'] = POLICY
    if metrics.get('e8_failure') is None:      # unknown stays unknown (frozen evidence checks)
        return metrics
    n = len(metrics.get('retrieved_gold_document_ids') or [])
    top = len(metrics.get('top_k_gold_document_ids') or [])
    count_rule = prof_e8(n, top)
    metrics['frozen_e8_failure'] = metrics['e8_failure']
    metrics['e8_count_rule'] = count_rule
    metrics['e8_suppressed_by_e7'] = bool(count_rule and explained_by_e7(metrics))
    metrics['e8_failure'] = count_rule and not metrics['e8_suppressed_by_e7']
    metrics['required_top_k_gold_documents'] = math.floor(n / 2) + 1 if n else 0
    return metrics


def install(e8_text=E8_MT):
    """Used by MESEC (multi-turn wording) and SESEC (install(E8_PROF))."""
    if _FROZEN:
        return
    frozen = validator.reranking_document_metrics
    _FROZEN['reranking_document_metrics'] = frozen
    for module in list(sys.modules.values()):
        if getattr(module, 'reranking_document_metrics', None) is frozen:
            module.reranking_document_metrics = reranking_document_metrics
    current = labels.FAILURE_CATEGORIES
    new = tuple(type(c)(c.code, c.name, e8_text, c.stage) if c.code == 'E8' else c for c in current)
    for module in list(sys.modules.values()):
        if getattr(module, 'FAILURE_CATEGORIES', None) is current:
            module.FAILURE_CATEGORIES = new


# ---- Final E8 (adopted 2026-12-09; applied by finalize.py after the engine run, replaces the engine's E8) ----
# Look only at the retrieved gold documents that are still in the selected context ("kept gold"):
#   1 kept gold  -> E8 unless it is ranked first;
#   2+ kept gold -> E8 unless more than half of them are in the top 3;
#   0 kept gold but gold was retrieved -> E8 (v2, user 2026-12-17: none of the retrieved gold reached the
#     generator, so the selected context has no relevant passage; the mtRAG annotators gave E7 + E8 on 40 of 43
#     such turns. v1 gave no E8 here);
#   no gold retrieved -> no E8 (nothing found is retrieval, E4; annotators: 0 of 79).
# So E7 and E8 can hold together. No model call. v1 decided after seeing the Raptor labels, v2 after seeing the labels
# of all 4 RAG_N files (disclose; report scores with v1 and v2).
KEPT_GOLD_POLICY = 'mesec_e8_kept_gold_rank_v2'
KEPT_GOLD_POLICY_V1 = 'mesec_e8_kept_gold_rank_v1'


def doc_id(item):
    return str(item.get('document_id') or item.get('doc_id') or item.get('id'))


def e8_kept_gold(row, version=2):
    gold = {doc_id(g) for g in row.get('gold_documents') or []}
    retrieved = list(dict.fromkeys(doc_id(d) for d in row.get('retrieved_documents') or []))
    selected = [doc_id(d) for d in row.get('selected_passages') or []]
    found = [g for g in retrieved if g in gold]
    kept = [g for g in found if g in selected]
    ranks = [selected.index(g) + 1 for g in kept]
    if not kept:
        status = 'failure' if found and version >= 2 else 'pass'
    elif len(kept) == 1:
        status = 'failure' if ranks[0] != 1 else 'pass'
    else:
        status = 'failure' if sum(r <= 3 for r in ranks) / len(kept) <= 0.5 else 'pass'
    return dict(policy=KEPT_GOLD_POLICY if version >= 2 else KEPT_GOLD_POLICY_V1, status=status, retrieved_gold=found, kept_gold=kept, kept_ranks=ranks)


def apply_e8_kept_gold(pred, row):
    """Replace the engine's E8 in final_detection.failures by the kept-gold rule. Returns the rule record."""
    fd = pred.setdefault('final_detection', {})
    rule = e8_kept_gold(row)
    labels = set(fd.get('failures') or []) - {'E8'}
    if rule['status'] == 'failure':
        labels.add('E8')
    fd['e8_rule'] = dict(rule, engine_e8_before='E8' in (fd.get('failures') or []))
    fd['failures'] = sorted(labels, key=lambda x: int(x[1:]))
    return fd['e8_rule']
