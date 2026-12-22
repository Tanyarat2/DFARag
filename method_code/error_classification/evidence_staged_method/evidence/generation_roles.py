"""Claim-specific passage roles for the opt-in generation assessment.

Occurrence checks are structural checks, not independent semantic verification.
"""
import copy

ROLES = ('supports', 'contradicts', 'misinterpreted_source', 'related_context', 'insufficient')
TARGET_ROLES = ('supports', 'contradicts', 'misinterpreted_source')


def resolve_roles(judgment, passages):
    rows = judgment.get('evidence_roles')
    errors, resolved, seen = [], [], set()
    if not isinstance(rows, list):
        return [], ['evidence_roles must be a list']
    for row in rows:
        if not isinstance(row, dict): errors.append('Evidence role must be an object'); continue
        key, role = row.get('passage_id'), row.get('role')
        if not isinstance(key,str) or key not in passages or role not in ROLES or row.get('claim_id') != judgment.get('claim_id'):
            errors.append('Evidence roles require this claim_id, an actual passage ID and a known role'); continue
        if not isinstance(row.get('justification'), str) or not row['justification'].strip():
            errors.append('Explain the passage role for this complete assertion'); continue
        if (key, role) in seen: continue
        seen.add((key, role))
        resolved.append(dict(copy.deepcopy(row), **copy.deepcopy(passages[key])))
    return resolved, errors


ROLE_INSTRUCTIONS = (
    '\nCLAIM-SPECIFIC EVIDENCE ROLES: Return evidence_roles for each claim, entries '
    '{claim_id,passage_id,role,justification}. Roles are supports (entails the complete assertion), '
    'contradicts (actually conflicts with this assertion), misinterpreted_source (a specific supplied '
    'proposition demonstrably transformed or rebound in this assertion), related_context (same topic '
    'but does not establish or conflict with the asserted attribute), insufficient (indeterminate). '
    'Classify each selected source/counterevidence/relationship passage for THIS claim, not another '
    'claim sharing its span. Existing source proposals are fallible. A related event/year does not '
    'establish its location or attendance. Related context may be cited with not_established and '
    'does not veto E10. Keep supports separate from genuine counterevidence. Changed requires '
    'misinterpreted_source, not merely related_context or absence of support. E10 still requires '
    'a specific unsupported added detail, complete permitted context, inspected inputs and the '
    'existing fabrication assessment excluding premises/inference/permitted outside knowledge. '
    'An insufficient role alone establishes no failure. Do not choose changed just to satisfy a '
    'citation format; unsupported new attributes are not automatically misinterpretations.')
