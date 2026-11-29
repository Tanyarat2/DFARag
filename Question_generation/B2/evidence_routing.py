"""Route questions by verified, source-scoped evidence findings, never error labels."""

RETRIEVAL_SCOPES = {'retrieval_review', 'experiment_retrieval'}
SELECTION_TO_RETRIEVAL = {'selection_review': 'retrieval_review',
                          'experiment_selection': 'experiment_retrieval'}
COVERAGE = {'sufficient', 'partial', 'none', 'unknown'}
ALIGNMENT = {'addresses', 'partially_addresses', 'substitutes', 'unclear'}


def finding_kind(scope):
    if scope in RETRIEVAL_SCOPES:
        return 'retrieval'
    if scope in SELECTION_TO_RETRIEVAL:
        return 'selection'
    return 'alignment' if scope == 'turn_alignment' else None


def validate_finding(verification, payload):
    """Useful evidence must be a quoted passage in the stage actually being checked."""
    kind = finding_kind(payload['scope'])
    if not kind:
        return
    finding = verification.get('finding')
    keys = ({'kind', 'requested_information', 'answered_information', 'relationship',
             'acknowledges_followup', 'reason'} if kind == 'alignment' else
            {'kind', 'coverage', 'useful_passage_ids', 'missing_information', 'reason'})
    if not isinstance(finding, dict) or set(finding) != keys or finding.get('kind') != kind:
        raise ValueError(f'{kind} verification requires its structured finding fields')
    if not isinstance(finding['reason'], str) or not finding['reason'].strip():
        raise ValueError('Finding needs a specific reason')
    supported = verification['status'] == 'supported'
    if kind == 'alignment':
        if (finding['relationship'] not in ALIGNMENT or type(finding['acknowledges_followup']) is not bool
                or any(not isinstance(finding[k], str) or not finding[k].strip()
                       for k in ('requested_information', 'answered_information'))):
            raise ValueError('Alignment must distinguish requested information, answered information and their relationship')
        if not supported and finding['relationship'] != 'unclear':
            raise ValueError('An unverified alignment conclusion must remain unclear')
        return
    coverage, ids = finding['coverage'], finding['useful_passage_ids']
    if (coverage not in COVERAGE or not isinstance(ids, list)
            or any(not isinstance(cid, str) for cid in ids) or len(set(ids)) != len(ids)
            or not isinstance(finding['missing_information'], str)):
        raise ValueError('Invalid stage coverage or useful passage IDs')
    if not supported and coverage != 'unknown':
        raise ValueError('Unsupported/uncertain answers cannot establish stage coverage')
    if coverage in {'sufficient', 'partial'} and not ids:
        raise ValueError('Useful coverage needs at least one quoted useful passage')
    if coverage in {'none', 'unknown'} and ids:
        raise ValueError('None/unknown coverage cannot claim useful passages')
    if coverage in {'partial', 'none', 'unknown'} and not finding['missing_information'].strip():
        raise ValueError('Incomplete coverage needs a specific missing information or uncertainty statement')
    if coverage == 'sufficient' and finding['missing_information'].strip():
        raise ValueError('Sufficient coverage cannot also claim a missing part of the same target')
    source = (('experiment_retrieved' if payload['scope'] == 'experiment_retrieval' else 'retrieved_candidates')
              if kind == 'retrieval' else
              ('experiment_selected' if payload['scope'] == 'experiment_selection' else 'selected_context'))
    records = {str(p['chunk_id']): p for p in payload['scoped_records']}
    cited = {str(c['chunk_id']) for c in verification['evidence']}
    if any(cid not in records or records[cid].get('source') != source or cid not in cited for cid in ids):
        raise ValueError('Useful passage IDs must cite exact evidence from the reviewed stage, not a reference/other stage')


def retrieval_finding(turns, target_id, selection_scope):
    scope = SELECTION_TO_RETRIEVAL[selection_scope]
    for turn in reversed(turns):
        if turn.get('target_id') != target_id or turn.get('evidence_scope') != scope:
            continue
        review = turn.get('evidence_verification') or {}
        finding = review.get('finding') or {}
        if review.get('status') == 'supported' and finding.get('kind') == 'retrieval':
            return finding
    return None


def selection_gate(turns, target_id, scope):
    finding = retrieval_finding(turns, target_id, scope)
    if finding is None:
        return False, 'Needs a verified retrieval finding for this same target and execution.'
    if finding['coverage'] not in {'sufficient', 'partial'}:
        return False, 'Retrieval found no verified useful evidence for this target; selection loss is not established.'
    return True, 'Investigate retention of the verified useful evidence, including equivalent selected support.'


def routing_state(scopes, assessment, turns, strategy='dynamic'):
    """Expose allowed choices and reasons so a model need not guess routing rules."""
    used = {(t.get('target_id'), t.get('evidence_scope', t.get('scope'))) for t in turns}
    allowed, ledger = [], []
    for target in assessment.get('targets', []):
        tid = target['target_id']
        for scope, records in scopes.items():
            if records is None:
                continue
            if scope in SELECTION_TO_RETRIEVAL and strategy == 'dynamic':
                ready, reason = selection_gate(turns, tid, scope)
                ledger.append({'target_id': tid, 'requirement': target['requirement'], 'selection_scope': scope,
                               'selection_ready': ready, 'reason': reason,
                               'selection_investigated': (tid, scope) in used,
                               'retrieval_finding': retrieval_finding(turns, tid, scope)})
                if not ready:
                    continue
            if (tid, scope) in used:
                continue
            allowed.append({'target_id': tid, 'scope': scope})
    return {'allowed_target_scope_pairs': allowed, 'selection_routes': ledger}


FINDING_INSTRUCTIONS = '''
For retrieval_review/experiment_retrieval return an additional "finding":
{"kind":"retrieval","coverage":"sufficient|partial|none|unknown",
 "useful_passage_ids":["supplied candidate record ID"],
 "missing_information":"exact unmet detail, or empty if sufficient","reason":"..."}.
For selection_review/experiment_selection use the same fields with kind="selection"
and useful_passage_ids naming SELECTED evidence. Coverage describes the information
needed for the SAME material_requirement, not broad topic similarity or matching IDs.
Useful IDs must occur in your evidence quotes from the reviewed stage. A statement
about an earlier state does not establish that the state changed at the requested
time; evidence about a related concept does not establish the requested relation.
Inspect the actual entity, relation and time without assuming any particular error.
"none" means no useful support for this precise target in the supplied pool;
"partial" identifies the useful supported part and the missing part separately.
Inspect the whole pool before claiming absence. References and original answers
cannot count as useful retrieved/selected passages. Equivalent selected evidence
can preserve information even when the original supporting passage ID was dropped.
Provenance uncertainty is separate from semantic coverage: describe the supplied
records provisionally; do not reject a scoped entailment solely for file lineage.
For unsupported/uncertain diagnostic answers use coverage="unknown", useful IDs=[]
and explain the uncertainty. Do not promote an unsupported answer into a finding.

For turn_alignment return an additional "finding":
{"kind":"alignment","requested_information":"current relation/question type",
 "answered_information":"relation/question type actually answered",
 "relationship":"addresses|partially_addresses|substitutes|unclear",
 "acknowledges_followup":true,"reason":"..."}.
Acknowledging a correction or repeating its words does not by itself resolve the
current request. Identify what the user currently needs and what the answer
actually explains. Conversely a relevant partial response is not automatically a
substitution of a different question. Explain the distinction using exact current
question/answer quotes and history when needed. Do not assume either alignment or
misalignment from the failed-turn seed. Unsupported/uncertain reviews must use
relationship="unclear". These findings assign NO failure code or primary cause.
'''
