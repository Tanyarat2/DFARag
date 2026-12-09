"""MTRAG-only exposure proofs and claim-level grounding; never infer exposure from dialogue."""
import copy
import hashlib
import json
import re

POLICY = 'mtrag_history_exposure_grounding_v1'
STATES = ('exposed', 'not_exposed', 'unknown')
GROUNDING = ('supported', 'contradicted', 'unverified')
QWEN_USER_ONLY_SYSTEM_SHA256 = '28738c7f3070d97051b3f4e0abed57a8c772a17ab5fe4523f5703ad0a1cf5952'
USER_TEMPLATE = '''Previous User Turns (JSON data):
{history}

Original User Turn Question (JSON data):
{current}

Rewritten Retrieval Query (JSON data; search hint only):
{rewritten}

Retrieved Evidence (JSON data; empty list means no evidence retrieved):
{evidence}

Answer the latest original user turn now.'''


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def target_fingerprint(row):
    packet = {k: row.get(k) for k in ('case_id', 'task_id', 'turn', 'question', 'answer', 'history')}
    for field in ('selected_passages', 'retrieved_documents'):
        items = row.get(field)
        packet[field] = None if items is None else [dict(
            id=str(p.get('id', p.get('chunk_id'))), text=p['text'], title=p.get('title', ''),
            doc_id=str(p.get('doc_id', p.get('document_id', (p.get('metadata') or {}).get(
                'doc_id', (p.get('metadata') or {}).get('document_id', p.get('id', p.get('chunk_id'))))))),
            kind=p.get('kind', (p.get('metadata') or {}).get('kind', 'passage'))) for p in items]
    return digest(packet)


def verify_exposure(row, proof):
    """Verify complete recorded chat history, or a schema-2 Qwen reconstruction.

    Hashes bind to supplied execution artifacts, not cryptographic signatures.
    An unsupported configuration/schema number alone is deliberately insufficient.
    """
    history = row.get('history') or []
    if proof is None:
        return ['unknown'] * len(history)
    if not isinstance(proof, dict) or proof.get('target_fingerprint') != target_fingerprint(row):
        raise ValueError('History exposure proof does not match target execution')
    messages = proof.get('messages')
    if (not isinstance(messages, list) or not messages or any(not isinstance(m, dict) or
            m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str) for m in messages) or
            digest(messages) != proof.get('recorded_messages_sha256')):
        raise ValueError('History exposure prompt hash mismatch')
    if proof.get('kind') == 'recorded_chat_messages':
        indices = proof.get('history_indices')
        if (not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(history) for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError('Invalid exposure history indices; target/future messages are forbidden')
        prefix = messages[1:] if messages[0].get('role') == 'system' else messages
        if (not prefix or prefix[:-1] != [history[i] for i in indices] or
                prefix[-1] != {'role': 'user', 'content': row['question']}):
            raise ValueError('Recorded chat history does not match designated target')
        exposed = set(indices)
    elif proof.get('kind') == 'qwen_user_history_v2':
        # Reconstruct the *entire* schema-2 input, not substring-search for a
        # history sentence that might coincidentally occur in selected evidence.
        clean = lambda s: re.sub(r'\x00+', ' ', s)
        previous = [{'turn': n, 'question': clean(m['content'])}
                    for n, m in enumerate((m for m in history if m['role'] == 'user'), 1)]
        evidence = [{'label': f'[{n}]', 'id': str(p.get('id', p.get('chunk_id'))),
                     'kind': 'summary' if p.get('kind', (p.get('metadata') or {}).get('kind')) == 'summary' else 'passage',
                     'title': clean(p.get('title', '')), 'text': clean(p['text'])}
                    for n, p in enumerate(row.get('selected_passages') or [], 1)]
        content = USER_TEMPLATE.format(history=json.dumps(previous, ensure_ascii=False, indent=2),
            current=json.dumps({'turn': row['turn'], 'question': clean(row['question'])}, ensure_ascii=False, indent=2),
            rewritten=json.dumps(clean(proof['rewritten_query']), ensure_ascii=False),
            evidence=json.dumps(evidence, ensure_ascii=False, indent=2))
        if (len(messages) != 2 or messages[0].get('role') != 'system' or
                messages[1] != {'role': 'user', 'content': content} or
                hashlib.sha256(messages[0]['content'].encode()).hexdigest() != proof.get('system_prompt_sha256') or
                proof.get('system_prompt_sha256') != QWEN_USER_ONLY_SYSTEM_SHA256):
            raise ValueError('Qwen history reconstruction differs from recorded input')
        # The upstream system prompt is itself recorded; it must explicitly
        # declare user-only history, rather than smuggling assistant turns.
        if 'No previous assistant answers are supplied' not in messages[0]['content']:
            raise ValueError('Qwen proof needs the verified user-only prompt contract')
        exposed = {i for i, m in enumerate(history) if m['role'] == 'user'}
    else:
        raise ValueError('Unsupported history exposure proof kind')
    return ['exposed' if i in exposed else 'not_exposed' for i in range(len(history))]


def project_history(row, case, history_status):
    """Keep origin evidence and independent grounding separate at exact claim spans."""
    from ..validation.validator import check_citation
    history = row.get('history') or []
    if case.get('pipeline_metadata', {}).get('history_input_policy', 'recorded-exposure') != 'recorded-exposure':
        raise ValueError('Generator history needs verified original exposure; reprepare with recorded-exposure')
    proof = copy.deepcopy(row.get('generator_history_evidence'))
    states = verify_exposure(row, proof)
    annotations = copy.deepcopy(row.get('history_grounding', []))
    if not isinstance(annotations, list):
        raise ValueError('history_grounding must be a list')
    if any(not isinstance(a, dict) or type(a.get('message_index')) is not int or
           not 0 <= a['message_index'] < len(history) for a in annotations):
        raise ValueError('History grounding references a target/future or missing message')
    records = []
    for i, message in enumerate(history):
        claims = []
        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise ValueError('History grounding entries must be objects')
            if type(annotation.get('message_index')) is not int or not 0 <= annotation['message_index'] < len(history):
                raise ValueError('History grounding references a target/future or missing message')
            if annotation['message_index'] != i:
                continue
            quote, status = annotation.get('quote'), annotation.get('status')
            if not isinstance(quote, str) or not quote.strip() or quote not in message['content'] or status not in GROUNDING:
                raise ValueError('Grounding needs an exact historical assertion and valid status')
            links = annotation.get('evidence', [])
            if not isinstance(links, list):
                raise ValueError('Grounding evidence must be a list')
            for link in links:
                if (not isinstance(link, dict) or link.get('source') not in
                        ('generation_context', 'indexed_chunks', 'source_documents', 'historical_evidence') or
                        not link.get('quote') or check_citation(link, case)):
                    raise ValueError('Grounding needs independent exact source evidence; dialogue cannot verify itself')
            if status != 'unverified' and (not links or not annotation.get('reviewed_by') or not annotation.get('reason')):
                raise ValueError('Supported/contradicted grounding requires linked evidence and an explicit review')
            if message['role'] == 'assistant' and annotation.get('use') == 'task_premise':
                authorization = annotation.get('premise_authorization')
                if (not isinstance(authorization, dict) or authorization.get('source') != 'original_question' or
                        not authorization.get('quote') or check_citation(authorization, case) or
                        not annotation.get('reviewed_by') or not annotation.get('reason')):
                    raise ValueError('Assistant task premises need a reviewed exact current-user authorization, not automatic world-fact promotion')
            claims.append(annotation)
        records.append({'id': f"history_{message['role']}_{i}", 'role': message['role'],
            'text': message['content'], 'history_message_index': i, 'exposure': states[i],
            'evidence_role': 'user_task_premise_only' if message['role'] == 'user' else 'assistant_statement_origin',
            'grounding_status': 'unverified', 'grounding_claims': claims})
    supplied = [copy.deepcopy(r) for r in records if r['exposure'] == 'exposed' and r['text'].strip()]
    complete = history_status == 'complete' and 'unknown' not in states
    audit = {'policy': POLICY, 'proof': proof, 'grounding_annotations': annotations,
        'messages': records, 'exposure_complete': complete,
        'counts': {s: states.count(s) for s in STATES}}
    if 'history_input_policy' in case.get('pipeline_metadata', {}):
        audit.update(availability_basis='verified_original_execution' if proof is not None else 'unknown_original_execution',
                     execution_prompt_verified=proof is not None)
    return supplied, audit, 'complete' if complete else 'partial exposure unresolved'


def enabled(case):
    return case.get('pipeline_metadata', {}).get('history_evidence_policy') == POLICY


def citation_metadata(case, citation):
    if not enabled(case) or citation.get('source') != 'generation_history':
        return None
    return next((m for m in case.get('generation_history', []) if m['id'] == citation.get('item_id')), None)


def usable_support(case, citation):
    """An origin match is not independent factual support. User premises remain typed."""
    if not enabled(case) or citation.get('source') != 'generation_history':
        return True
    record = citation_metadata(case, citation)
    if not record or record['exposure'] != 'exposed' or not citation.get('quote'):
        return False
    quote = citation['quote']
    claims = [c for c in record['grounding_claims'] if quote in c['quote']]
    if any(c['status'] == 'contradicted' for c in claims):
        return False
    if any(c['status'] == 'supported' for c in claims):
        return True
    # Availability of a user premise is not a claim of independent world truth.
    return any(c.get('use') == 'task_premise' and (record['role'] == 'user' or
               c.get('premise_authorization')) for c in claims)


def support_present(case, evidence):
    return any(e.get('source') in ('generation_context', 'generation_history') and e.get('quote')
               and usable_support(case, e) for e in evidence)


def audit_sources(case, evidence):
    return [{'source': e.get('source'), 'item_id': e.get('item_id'),
             'history': copy.deepcopy(citation_metadata(case, e))} for e in evidence]


def prompt_metadata(case):
    audit = case.get('history_evidence') or {}
    return {'policy': audit.get('policy'), 'counts': audit.get('counts'),
        **({key: audit[key] for key in ('availability_basis', 'execution_prompt_verified') if key in audit}),
        'exposure_complete': audit.get('exposure_complete'),
        'messages': [{k: copy.deepcopy(v) for k, v in m.items() if k != 'text'}
                     for m in audit.get('messages', [])]}


def annotate_trace(case, facts, traced):
    if not enabled(case):
        return
    for fact, row in zip(facts['facts'], traced):
        stage = row['generator']
        stage['available_origin_evidence'] = copy.deepcopy(stage.get('evidence', []))
        if stage['status'] == 'present' and not support_present(case, stage.get('evidence', [])):
            stage.update(status='unknown', reason='History establishes an exposed statement origin, but usable factual support is unverified or contradicted.')
        span = fact.get('supporting_text')
        matches = [m for m in case['history_evidence']['messages']
                   if isinstance(span, str) and span.strip() and span in m['text']]
        row['history_coverage'] = {'current_retrieval': row['retrieval']['status'],
            'current_selected_support': any(e.get('source') == 'generation_context' for e in stage.get('evidence', [])),
            'history_matches': [{'message_index': m['history_message_index'], 'role': m['role'],
                'exposure': m['exposure'], 'grounding_claims': copy.deepcopy(m['grounding_claims'])} for m in matches],
            'effective_generator_support': stage['status'],
            'e4_policy_unchanged': True}


def guard_generation(record, case):
    """Additional MTRAG admission gate, without changing the existing validators."""
    if not enabled(case):
        return
    held = record.setdefault('history_held_checks', {})
    for code, finding in record.get('checks', {}).items():
        if code not in ('E12', 'E13', 'E14', 'E15', 'E16') or finding.get('status') != 'defect':
            continue
        if not support_present(case, finding.get('evidence', [])):
            held[code] = copy.deepcopy(finding)
            finding.update(status='unknown', reason='No usable quoted evidence in the verified generator input establishes this mechanism.')


INSTRUCTIONS = (
    'History evidence policy mtrag_history_exposure_grounding_v1: availability follows the recorded '
    'history_evidence policy and verified original execution proof. The complete preceding user AND '
    'assistant dialogue remains available for interpretation, but it is not proof of generator exposure. '
    'Absent proof means unknown, never automatically exposed. Do not generalize a user-only Vector '
    'execution to other methods or request formats. '
    'Only generation_history records marked exposed are available as generator-input origins. '
    'Keep current selected passages, exposed user premises, exposed assistant origins, unavailable history, '
    'and evaluator gold/index corroboration separate. An exposed assistant statement establishes origin, '
    'not truth: inspect its exact grounding_claims; unverified or contradicted claims cannot alone establish '
    'usable factual support or sufficient answerability. A reviewed explicit current-user instruction can '
    'authorize an exposed historical statement as a conditional task premise; evaluate calculations from '
    'that premise separately from its world truth. User premises/instructions are not independently '
    'verified world facts; questions and conjectures do not assert operands. If a required operand is absent '
    'from selected passages and exposed history, E12/E16 cannot assume it was supplied. Do not infer E9/E10 '
    'merely from missing operands. E9 remains gold-based. E11 still requires observable origin evidence. '
    'Faithful repetition of an unverified historical statement leaves factual grounding unresolved; it is '
    'not newly invented solely because it lacks independent verification. Current reliable evidence can '
    'contradict history; identify the specific source and misuse rather than treating old statements as true. '
    'Never promote historical statements or evaluator gold to retrieved/selected/indexed documents. '
)
