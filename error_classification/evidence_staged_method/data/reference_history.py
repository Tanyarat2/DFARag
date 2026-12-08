"""Recover evaluator-only prior references from explicitly selected mtRAG tasks.

No inference, fuzzy matching, document loading or modification of execution
history. Unmatched/ambiguous turns remain absent, with a separate recovery audit.
"""
import copy
import hashlib
import json
from pathlib import Path
import re

POLICY = 'mtrag_reference_history_recovery_v1'
IDENTITY = {'conversation_id': None, 'task_id': None, 'turn': None, 'dataset': None, 'Collection': None}
TEXT_FIELDS = dict(IDENTITY, input=[{'speaker': None, 'text': None}])
ANSWER_FIELDS = dict(TEXT_FIELDS, targets=[{'text': None}])


def _skip(text, index):
    """Skip unselected JSON (notably contexts) without constructing its values."""
    while index < len(text) and text[index].isspace(): index += 1
    if index >= len(text): raise ValueError('Incomplete JSON value')
    if text[index] == '"':
        index += 1
        while index < len(text):
            if text[index] == '\\': index += 2
            elif text[index] == '"': return index + 1
            else: index += 1
        raise ValueError('Unclosed JSON string')
    if text[index] in '{[':
        stack = [text[index]]; index += 1
        while index < len(text):
            char = text[index]
            if char == '"': index = _skip(text, index); continue
            if char in '{[': stack.append(char)
            elif char in '}]':
                if not stack or (stack.pop(), char) not in (('{', '}'), ('[', ']')):
                    raise ValueError('Unbalanced JSON')
                if not stack: return index + 1
            index += 1
        raise ValueError('Unclosed JSON collection')
    end = index
    while end < len(text) and text[end] not in ',}] \r\n\t': end += 1
    json.loads(text[index:end])
    return end


def project_json(text, fields):
    """Read only selected object/array fields; ignored document bodies stay opaque."""
    decoder = json.JSONDecoder()
    def space(index):
        while index < len(text) and text[index].isspace(): index += 1
        return index
    def read(index, spec):
        index = space(index)
        if spec is None:
            if index < len(text) and text[index] in '{[':
                return None, _skip(text, index)
            return decoder.raw_decode(text, index)
        opener, closer = ('{', '}') if isinstance(spec, dict) else ('[', ']')
        if index >= len(text) or text[index] != opener:
            return None, _skip(text, index)
        value = {} if isinstance(spec, dict) else []
        index = space(index + 1); seen = set()
        if index < len(text) and text[index] == closer: return value, index + 1
        while index < len(text):
            if isinstance(spec, dict):
                key, index = decoder.raw_decode(text, index)
                if not isinstance(key, str) or key in seen: raise ValueError('Duplicate/non-string source field')
                seen.add(key); index = space(index)
                if index >= len(text) or text[index] != ':': raise ValueError('Expected JSON colon')
                index = space(index + 1)
                if key in spec:
                    value[key], index = read(index, spec[key])
                else:
                    index = _skip(text, index)
            else:
                item, index = read(index, spec[0]); value.append(item)
            index = space(index)
            if index < len(text) and text[index] == closer: return value, index + 1
            if index >= len(text) or text[index] != ',': raise ValueError('Expected JSON separator')
            index = space(index + 1)
        raise ValueError('Incomplete selected JSON')
    result, end = read(0, fields)
    if text[end:].strip(): raise ValueError('Trailing source content')
    if not isinstance(result, dict): raise ValueError('mtRAG task must be a JSON object')
    return result


def _number(value):
    if type(value) is int and value > 0: return value
    if isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*', value): return int(value)
    return None


def _domain(value):
    if not isinstance(value, str): return None
    value = value.strip().lower()
    if value in ('clapnq', 'cloud', 'fiqa', 'govt'): return value
    if value == 'fiaq': return 'fiqa'  # Documented upstream domain spelling alias.
    if re.match(r'^mt-rag-ibmcloud(?:-|$)', value): return 'cloud'
    found = [d for d in ('clapnq', 'cloud', 'fiqa', 'govt') if re.match(r'^mt-rag-' + d + r'(?:-|$)', value)]
    return found[0] if len(found) == 1 else None


def _target(row):
    """Require the saved conversation/task/domain/turn anchors to agree."""
    ident, task, turn = row.get('id'), row.get('task_id'), row.get('turn')
    dataset_turn = _number(row.get('dataset_turn'))
    if (not isinstance(ident, str) or not ident or type(turn) is not int or turn < 1
            or dataset_turn != turn or task != ident + '<::>' + str(turn)):
        return None, 'saved_target_identity_or_turn_mismatch'
    domains = [row.get('domain')]
    metadata = row.get('input_metadata') or {}
    if not isinstance(metadata, dict): return None, 'saved_dataset_identifier_missing'
    if metadata.get('dataset') is not None: domains.append(metadata['dataset'])
    normalized = [_domain(d) for d in domains]
    if None in normalized or len(set(normalized)) != 1:
        return None, 'saved_dataset_identifier_missing_or_conflicting'
    history = row.get('history')
    if (not isinstance(history, list) or len(history) != 2 * (turn - 1)
            or any(not isinstance(m, dict) or m.get('role') != ('user' if i % 2 == 0 else 'assistant')
                   or not isinstance(m.get('content'), str) for i, m in enumerate(history))
            or not isinstance(row.get('question'), str)):
        return None, 'saved_history_incomplete_or_unaligned'
    questions = [m['content'].strip() for m in history if m['role'] == 'user'] + [row['question'].strip()]
    if not all(questions): return None, 'saved_question_missing'
    return dict(conversation_id=ident, task_id=task, turn=turn, domain=normalized[0], questions=questions,
                current_reference=row.get('gold')), None


def _messages(record, turn):
    messages = record.get('input')
    if not isinstance(messages, list) or len(messages) != 2 * turn - 1:
        return None
    result = []
    for i, message in enumerate(messages):
        if (not isinstance(message, dict) or message.get('speaker') not in
                (('user',) if i % 2 == 0 else ('agent', 'assistant'))
                or not isinstance(message.get('text'), str)):
            return None
        result.append(message['text'])
    return result


def _validate_record(record, target, turn, collection=None, dataset=None):
    task = target['conversation_id'] + '<::>' + str(turn)
    if (record.get('conversation_id') != target['conversation_id'] or record.get('task_id') != task
            or _number(record.get('turn')) != turn): return None, 'source_identity_or_turn_mismatch'
    if _domain(record.get('Collection')) != target['domain']:
        return None, 'source_collection_mismatch'
    if not isinstance(record.get('dataset'), str) or not record['dataset'].strip():
        return None, 'source_dataset_missing'
    if (collection is not None and record.get('Collection') != collection
            or dataset is not None and record.get('dataset') != dataset):
        return None, 'source_dataset_version_mismatch'
    messages = _messages(record, turn)
    if messages is None: return None, 'source_message_turn_alignment_invalid'
    if [q.strip() for q in messages[::2]] != target['questions'][:turn]:
        return None, 'source_question_prefix_mismatch'
    return messages, None


def recover_reference_history(rows, sources):
    """Return new rows with previous references and a provenance audit; no mutation.

    Sources are explicit official generation-task JSONL files. Only requested
    target anchors and their preceding tasks are indexed. Each prior reference
    must occur in the anchored reference dialogue AND that prior task's targets.
    Multiple exports, if supplied, must independently agree. Duplicate records
    are ambiguous even if their text happens to be identical.
    """
    paths = [Path(p).resolve() for p in sources]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Use one or more distinct explicit reference task files')
    targets = [_target(row) for row in rows]
    needed = set()
    for target, error in targets:
        if target is None: continue
        needed.add(target['task_id'])
        for turn in range(1, target['turn']):
            task = target['conversation_id'] + '<::>' + str(turn)
            needed.add(task)
    indexes, descriptors = [], []
    for path in paths:
        if path.suffix != '.jsonl': raise ValueError('Reference recovery requires official generation-task JSONL exports')
        index, hasher = {}, hashlib.sha256()
        with path.open('rb') as stream:
            for line_number, line in enumerate(stream, 1):
                hasher.update(line)
                if not line.strip(): continue
                text = line.decode('utf-8')
                identity = project_json(text, IDENTITY)
                if identity.get('task_id') not in needed: continue
                record = project_json(text, ANSWER_FIELDS)
                index.setdefault(identity['task_id'], []).append((record, line_number))
        indexes.append(index)
        descriptors.append(dict(path=str(path), sha256=hasher.hexdigest(), format='official_mtrag_generation_tasks_jsonl'))
    output = []
    for original, (target, error) in zip(rows, targets):
        row = copy.deepcopy(original)
        count = max(0, original.get('turn', 1) - 1) if type(original.get('turn')) is int else 0
        audit = dict(policy=POLICY, source_files=copy.deepcopy(descriptors),
            matching='Exact IDs and turns, matching dataset/collection and complete user-question prefix; strip-only text normalization.',
            requested=count, recovered=0, unresolved=count, turns=[], anchor_status='unresolved',
            execution_exposure_changed=False, historical_documents_loaded=False)
        anchors = []
        for index in indexes if target is not None else []:
            candidates = index.get(target['task_id'], [])
            if len(candidates) != 1:
                error = 'anchor_task_ambiguous' if candidates else 'anchor_task_missing'; break
            record, line = candidates[0]
            messages, error = _validate_record(record, target, target['turn'])
            if error: break
            gold = target['current_reference']
            if isinstance(gold, str) and gold.strip():
                variants = record.get('targets') if isinstance(record.get('targets'), list) else []
                if not any(isinstance(v, dict) and isinstance(v.get('text'), str)
                           and v['text'].strip() == gold.strip() for v in variants):
                    error = 'source_current_reference_missing_or_mismatch'; break
            if anchors and (record['Collection'] != anchors[0][0]['Collection'] or record['dataset'] != anchors[0][0]['dataset']):
                error = 'anchor_dataset_versions_disagree'; break
            anchors.append((record, line, messages))
        if error:
            audit['reason'] = error
            audit['turns'] = [dict(turn_id=i, status='unresolved', reason=error) for i in range(1, count + 1)]
        else:
            audit['anchor_status'] = 'matched'
            audit['current_reference_check'] = ('matched' if isinstance(target['current_reference'], str)
                and target['current_reference'].strip() else 'not_available')
            recovered = []
            for turn in range(1, target['turn']):
                task, claims, links, reason = target['conversation_id'] + '<::>' + str(turn), [], [], None
                for index, source, anchor in zip(indexes, descriptors, anchors):
                    candidates = index.get(task, [])
                    if len(candidates) != 1:
                        reason = 'previous_task_ambiguous' if candidates else 'previous_task_missing'; break
                    record, line = candidates[0]
                    messages, reason = _validate_record(record, target, turn, anchor[0]['Collection'], anchor[0]['dataset'])
                    if reason: break
                    if [s.strip() for s in messages] != [s.strip() for s in anchor[2][:2 * turn - 1]]:
                        reason = 'reference_prefix_version_conflict'; break
                    reference = anchor[2][2 * turn - 1]
                    targets_ = record.get('targets') if isinstance(record.get('targets'), list) else []
                    alternatives = [t.get('text') for t in targets_ if isinstance(t, dict)
                                    and isinstance(t.get('text'), str) and t['text'].strip()]
                    matches = [a for a in alternatives if a.strip() == reference.strip()]
                    if not reference.strip() or not matches:
                        reason = 'reference_answer_missing_or_not_confirmed_by_previous_target'; break
                    # Preserve canonical source text, never synthesize a response.
                    claims.append(matches[0])
                    links.append(dict(source_sha256=source['sha256'], path=source['path'], line=line,
                        task_id=task, anchor_task_id=target['task_id'], anchor_line=anchor[1],
                        conversation_id=target['conversation_id'], turn=turn, dataset=record['dataset'], collection=record['Collection']))
                if not reason and len({a.strip() for a in claims}) != 1:
                    reason = 'reference_exports_disagree'
                if reason:
                    audit['turns'].append(dict(turn_id=turn, status='unresolved', reason=reason)); continue
                provenance = '; '.join(f"{Path(p['path']).name}:sha256={p['source_sha256']}:line={p['line']}" for p in links)
                recovered.append(dict(turn_id=turn, question=original['history'][2 * (turn - 1)]['content'],
                    gold_answer=claims[0], provenance=f'mtRAG {task}; ' + provenance))
                audit['turns'].append(dict(turn_id=turn, status='recovered', sources=links))
            existing = {r['turn_id']: r for r in row.get('reference_history', [])}
            for reference in recovered:
                old = existing.get(reference['turn_id'])
                if old is not None and (old.get('question') != reference['question'] or
                        not isinstance(old.get('gold_answer'), str) or old['gold_answer'].strip() != reference['gold_answer'].strip()):
                    raise ValueError('Explicit reference history conflicts with recovered original reference')
                existing[reference['turn_id']] = reference
            if existing:
                row['reference_history'] = [existing[i] for i in sorted(existing)]
            audit.update(recovered=len(recovered), unresolved=count - len(recovered))
        row['reference_history_recovery'] = audit
        output.append(row)
    return output
