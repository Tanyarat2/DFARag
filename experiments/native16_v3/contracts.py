"""Evidence and fairness contracts; quote validity never asserts semantic truth."""
import copy
import re
from common import ACTIVE_CODES, BUDGET, digest, require


def catalog(case, references=False):
    result = {}
    for key, field in [('query', 'original_question'), ('answer', 'original_rag_answer')]:
        if case.get(field):
            result[key] = dict(source=field, item_id=None, text=case[field], role=None)
    for field, prefix in [('conversation_history', 'history'), ('generation_history', 'genhistory'),
                          ('generation_context', 'context'), ('retrieved_candidates', 'retrieved'),
                          ('indexed_chunks', 'indexed'), ('source_documents', 'document')]:
        for i, item in enumerate(case.get(field) or [], 1):
            text = item if isinstance(item, str) else item.get('text', item.get('content', ''))
            if text:
                result[f'{prefix}_{i}'] = dict(source=field,
                    item_id=item.get('chunk_id', item.get('doc_id')) if isinstance(item, dict) else None,
                    text=text, role=item.get('role') if isinstance(item, dict) else None)
    identity = case.get('pipeline_metadata', {}).get('document_membership_enrichment', {})
    if references and identity.get('reference_passages_verified') is True:
        for i, item in enumerate(case.get('reference_passages') or [], 1):
            result[f'reference_{i}'] = dict(source='reference_passages', item_id=item['chunk_id'],
                text=item['text'], role=None, scope='Verified corpus excerpt, not original generator input or verified original index membership')
    return result


def citations(values, sources, allowed_sources=None):
    require(isinstance(values, list), 'citations must be a list')
    normalized = []
    for item in values:
        require(isinstance(item, dict), 'citation must have ref and exact quote')
        ref, quote = item.get('ref'), item.get('quote')
        require(ref in sources, f'Unknown citation ref: {ref}')
        source = sources[ref]
        require(isinstance(quote, str) and quote.strip() and quote in source['text'], f'Nonexact citation: {ref}')
        require(allowed_sources is None or source['source'] in allowed_sources, f'Wrong evidence scope: {ref}')
        normalized.append(dict(ref=ref, source=source['source'], item_id=source['item_id'], quote=quote))
    return normalized


def intent_input(case):
    # Neither the evaluated answer nor retrieved documents can define user intent.
    return {'question': case['original_question'], 'conversation_history': case.get('conversation_history', [])}


def validate_intent(value, case):
    require(isinstance(value, dict), 'Intent must be an object')
    require(value.get('query_role') in ('new_request', 'continuation', 'acknowledgment'), 'Invalid query_role')
    require(isinstance(value.get('resolved_request'), str) and value['resolved_request'].strip(), 'Missing resolved_request')
    require(isinstance(value.get('ambiguities'), list), 'ambiguities must be a list')
    anchors = value.get('anchors')
    require(isinstance(anchors, list) and anchors, 'Missing intent anchors')
    sources = {k: v for k, v in catalog(case).items() if v['source'] in ('original_question', 'conversation_history')}
    known = {}
    for anchor in anchors:
        require(isinstance(anchor, dict) and isinstance(anchor.get('id'), str), 'Invalid intent anchor')
        require(anchor['id'] not in known, 'Duplicate anchor id')
        ref = anchor.get('ref')
        citations([anchor], sources)
        if sources[ref]['role'] == 'assistant':
            require(anchor.get('use') == 'referent_only', 'Assistant history is discourse evidence, not user-required factual truth')
        known[anchor['id']] = anchor
    requirements = value.get('requirements')
    require(isinstance(requirements, list) and 1 <= len(requirements) <= 8, 'Need one to eight actual requirements')
    ids = set()
    for item in requirements:
        require(isinstance(item, dict), 'Requirement must be an object')
        rid = item.get('id')
        require(isinstance(rid, str) and rid and rid not in ids, 'Invalid/duplicate requirement id')
        ids.add(rid)
        require(isinstance(item.get('description'), str) and item['description'].strip(), 'Missing requirement description')
        refs = item.get('anchor_ids')
        require(isinstance(refs, list) and refs and all(ref in known for ref in refs), 'Requirement needs real anchors')
        require(any(sources[known[ref]['ref']]['source'] == 'original_question'
                    or sources[known[ref]['ref']]['role'] == 'user' for ref in refs), 'Requirement needs a user anchor')
        require(item.get('importance') in ('core', 'supporting'), 'Only user-required or necessary supporting aspects are allowed')
        terms = item.get('protected_terms')
        require(isinstance(terms, list), 'protected_terms must be a list')
        for term in terms:
            require(isinstance(term, str) and term.strip() and any(term in sources[a['ref']]['text'] for a in anchors), 'Protected term must occur in original dialogue')
    return copy.deepcopy(value)


def validate_question(value, intent, case, previous, *, allow_initial_stop=False):
    require(isinstance(value, dict), 'Candidate must be an object')
    if value.get('stop') is True:
        require(isinstance(value.get('reason'), str) and value['reason'].strip(), 'Stop needs reason')
        if not previous:
            require(allow_initial_stop, 'Cannot stop before one accepted material question')
            require(value.get('stop_basis') == 'original_answer_fully_supported',
                    'Initial stop needs original_answer_fully_supported basis')
            support = value.get('requirement_support')
            require(isinstance(support, list), 'Initial stop needs requirement_support')
            required = {r['id'] for r in intent['requirements']}
            require({entry.get('requirement_id') for entry in support} == required,
                    'Initial stop must cover every user requirement')
            sources = catalog(case)
            for entry in support:
                require(citations(entry.get('citations'), sources, {'generation_context'}),
                        'Initial stop needs exact selected-passage evidence for each requirement')
        return copy.deepcopy(value)
    requirements = {r['id']: r for r in intent['requirements']}
    rid = value.get('target_requirement_id')
    require(rid in requirements, 'Question must target a grounded requirement')
    text = value.get('question')
    require(isinstance(text, str) and text.strip(), 'Question is empty')
    require(value.get('category') in ('claim_verification_questions', 'missing_information_questions'), 'Invalid question category')
    require(value.get('probe_kind') in ('core_fact', 'contrastive_binding', 'supported_omission', 'necessary_decomposition', 'material_claim_check'), 'Invalid probe kind')
    require(value.get('answer_source_type') == 'corpus_factual', 'Native probes must ask corpus-answerable facts, not private user clarification')
    require(not re.search(r'\bare you (?:asking|using|trying|referring)\b|\bwhat (?:error|result).{0,50}\b(?:do|did) you (?:see|get)\b', text, re.I),
        'Do not ask the RAG system to supply private user intent, product choice, or observed error')
    if value['category'] == 'claim_verification_questions':
        anchor = value.get('claim_anchor')
        require(isinstance(anchor, dict) and anchor.get('ref') == 'answer', 'Claim verification needs an exact original-answer assertion')
        citations([anchor], catalog(case), {'original_rag_answer'})
        require(not re.match(r"^\s*I (?:do not have|don't have|don't know|cannot answer|do not know)", anchor['quote'], re.I),
            'An abstention is not a factual assertion; use missing_information_questions for unmet facts')
    require(isinstance(value.get('dependency_reason'), str) and value['dependency_reason'].strip(), 'Explain material dependency')
    require(isinstance(value.get('factual_target'), str) and value['factual_target'].strip(), 'Missing factual target')
    normalized = ' '.join(text.casefold().split()).rstrip('? .')
    require(all(normalized != ' '.join(p['question'].casefold().split()).rstrip('? .') for p in previous), 'Duplicate question')
    for term in requirements[rid]['protected_terms']:
        require(term.casefold() in text.casefold(), f'Preserve named concept/constraint: {term}')
    untested = {r['id'] for r in intent['requirements'] if r['importance'] == 'core'} - {p['target_requirement_id'] for p in previous}
    require(not untested or rid in untested, 'Investigate untouched core requirements before incidental refinements')
    if not previous:
        require(value['probe_kind'] != 'material_claim_check', 'First test must target the user need, not an answer-only detail')
    same_claim_checks = sum(
        1 for p in previous
        if p.get('target_requirement_id') == rid and p.get('probe_kind') == 'material_claim_check'
    )
    if value['probe_kind'] == 'material_claim_check':
        require(same_claim_checks < 2,
                'Do not enumerate more than two material claim checks on the same requirement; pivot to a distinct mechanism or stop')
    require(isinstance(value.get('suspect_context_refs', []), list), 'Invalid suspect context list')
    sources = catalog(case)
    require(all(ref in sources and sources[ref]['source'] == 'generation_context'
                for ref in value.get('suspect_context_refs', [])), 'Suspects must be actual original selected passages')
    return copy.deepcopy(value)


def preserve_question_scope(value, intent):
    """Add only user-supplied scope wording; reviewer still checks actual relevance."""
    result = copy.deepcopy(value)
    if not isinstance(result, dict) or result.get('stop') is True or not isinstance(result.get('question'), str):
        return result
    requirement = next((r for r in intent['requirements'] if r['id'] == result.get('target_requirement_id')), None)
    if requirement is None:
        return result
    missing = [term for term in requirement['protected_terms'] if term.casefold() not in result['question'].casefold()]
    if missing:
        before = result['question']
        result['question'] = 'Regarding '+', '.join('“'+term+'”' for term in missing)+': '+before
        result['wording_repair'] = {'kind': 'original_user_scope_frame', 'before': before, 'terms': missing,
            'limitation': 'Lexical preservation does not establish semantic relevance; candidate still requires review.'}
    return result


def validate_review(value, candidate):
    require(isinstance(value, dict) and isinstance(value.get('accepted'), bool), 'Review needs accepted boolean')
    require(isinstance(value.get('reason'), str) and value['reason'].strip(), 'Review needs reason')
    require(value.get('target_requirement_id') == candidate['target_requirement_id'], 'Reviewer cannot silently change target')
    require(value.get('rejection_type') in ('none', 'category_only', 'wording', 'unsupported_premise', 'duplicate_target', 'off_intent', 'missing_scope'), 'Invalid rejection type')
    if value.get('accepted') is False and value['rejection_type'] == 'category_only':
        require(value.get('required_category') in ('claim_verification_questions', 'missing_information_questions')
            and value['required_category'] != candidate['category'], 'Category-only rejection must specify a different required_category')
    return copy.deepcopy(value)


def validate_scope(value, sources):
    require(isinstance(value, dict), 'Scope answer must be an object')
    require(value.get('status') in ('supported', 'contradicted', 'not_found', 'unknown'), 'Invalid scoped answer status')
    require(isinstance(value.get('answer'), str) and isinstance(value.get('reason'), str), 'Scope answer/reason must be strings')
    checked = citations(value.get('citations'), sources)
    require(value['status'] not in ('supported', 'contradicted') or checked, 'A substantive scoped answer requires exact evidence')
    return dict(value, validated_citations=checked, semantic_correctness_verified=False)


def check_prerequisites(code, case, intent, fields, evidence, mechanism, sources):
    if code == 'E2':
        require(case.get('indexed_chunks') is not None and case.get('source_documents') is not None, 'Chunking needs original chunks and source')
    if code in ('E4', 'E5', 'E6', 'E7'):
        require('retrieved_candidates' in fields, 'Upstream diagnosis needs original retrieval evidence')
    if code == 'E4':
        require('indexed_chunks' in fields or case.get('pipeline_metadata', {}).get('original_index_membership_verified') is True,
            'E4 requires verified original index availability; corpus identity alone is insufficient')
    if code in ('E7', 'E8'):
        require(case.get('original_reranking_trace') is not None and isinstance(case.get('generation_context'), list), 'Reranking needs original trace')
        require('generation_context' in fields, 'Reranking needs selected-context evidence')
    if code == 'E8':
        distractors = mechanism.get('distractor_refs')
        require(isinstance(distractors, list) and distractors and all(ref in sources and sources[ref]['source'] == 'generation_context' for ref in distractors), 'E8 needs identified selected distractors, not document counts')
        require(set(distractors) <= {e['ref'] for e in evidence}, 'Quote each alleged distractor')
        require('original_rag_answer' in fields, 'E8 needs an original misleading-answer link')
        require(isinstance(mechanism.get('misleading_relation'), str) and mechanism['misleading_relation'].strip(), 'E8 needs a semantic misleading relation')
    if code in ('E9', 'E10', 'E12', 'E13', 'E14', 'E15', 'E16'):
        require('original_rag_answer' in fields, 'Generation failure needs original-answer quote')
    if code in ('E12', 'E13', 'E15', 'E16'):
        require(fields & {'generation_context', 'generation_history'}, 'Failure needs usable original generator support, not fresh retrieval')
    if code == 'E14':
        require(isinstance(mechanism.get('requested_need'), str) and isinstance(mechanism.get('answered_need'), str)
            and mechanism['requested_need'].strip() and mechanism['answered_need'].strip(), 'E14 needs requested-versus-answered need')
    if code == 'E9':
        scope = mechanism.get('unanswerable_scope')
        verified = case.get('pipeline_metadata', {}).get('corpus_unanswerability_verified') is True
        require((scope == 'corpus' and verified) or (scope == 'essential_ambiguity' and intent['ambiguities']),
            'E9 cannot follow from context-only absence or an optional answer claim')


def validate_prediction(value, case, intent, probes):
    require(isinstance(value, dict), 'Classification must be an object')
    checks = value.get('checks')
    require(isinstance(checks, list) and {c.get('code') for c in checks if isinstance(c, dict)} == set(ACTIVE_CODES)
        and len(checks) == len(ACTIVE_CODES), 'Assess each active code once; excluded codes are not classified')
    sources = catalog(case, references=True)
    requirements = {r['id'] for r in intent['requirements']}
    probe_ids = {p['probe_id'] for p in probes}
    normalized = []
    for item in checks:
        require(item.get('status') in ('supported', 'not_supported', 'unknown'), 'Invalid failure status')
        require(isinstance(item.get('reason'), str) and item['reason'].strip(), 'Missing failure reason')
        require(isinstance(item.get('requirement_ids'), list) and set(item['requirement_ids']) <= requirements, 'Unknown requirement id')
        require(isinstance(item.get('probe_ids'), list) and set(item['probe_ids']) <= probe_ids, 'Unknown probe id')
        evidence, rejected = [], []
        require(isinstance(item.get('citations'), list), 'citations must be a list')
        for citation in item['citations']:
            try:
                evidence.extend(citations([citation], sources))
            except ValueError as error:
                rejected.append({'citation': copy.deepcopy(citation), 'reason': str(error)})
        mechanism = item.get('mechanism')
        require(isinstance(mechanism, dict), 'Mechanism must be an object')
        code = item['code']
        normalized_item = dict(item, validated_citations=evidence, rejected_citations=rejected,
                               semantic_correctness_verified=False)
        if item['status'] == 'supported':
            try:
                require(item['requirement_ids'] and evidence and not rejected, 'Supported failure needs valid exact original evidence and grounded requirement')
                check_prerequisites(code, case, intent, {e['source'] for e in evidence}, evidence, mechanism, sources)
            except ValueError as error:
                normalized_item.update(status='unknown', model_proposed_status='supported',
                    prerequisite_error=str(error), reason=item['reason']+' [Unmet evidence prerequisite: '+str(error)+']')
        normalized.append(normalized_item)
    supported = [c['code'] for c in normalized if c['status'] == 'supported']
    primary = value.get('primary_failure')
    require(primary is None or primary in ACTIVE_CODES, 'Primary must be an active code or null')
    return dict(value, primary_failure=primary if primary in supported else None,
        checks=normalized, supported_failures=supported,
        automatically_assigned_failures=[], policy='semantic_requirement_attribution_v3')


def planning_packet(case, intent, previous, observations, arm):
    require(arm in ('b1', 'b2'), 'Invalid experimental arm')
    allowed = ('target_requirement_id', 'question', 'category', 'probe_kind', 'factual_target', 'dependency_reason')
    packet = {'original_question': case['original_question'], 'original_answer': case['original_rag_answer'],
        'intent': intent, 'source_catalog': catalog(case),
        'previous_questions': [{k: p[k] for k in allowed if k in p} for p in previous]}
    # The only treatment difference: B1 never sees probe outcomes while planning.
    if arm == 'b2':
        packet['previous_observations'] = observations
    return packet


def fairness_contract(case, intent):
    return {'version': 'fair_static_adaptive_v3', 'initial_information_sha256': digest(planning_packet(case, intent, [], [], 'b1')),
        'intent_sha256': digest(intent), 'budget': copy.deepcopy(BUDGET),
        'active_codes': list(ACTIVE_CODES), 'classifier_condition_blind': True}
