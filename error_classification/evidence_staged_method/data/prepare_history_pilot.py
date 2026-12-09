"""Offline selection manifest and exact original Vector prompt reconstruction. No model imports."""
import argparse
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

from .case_io import write_json
from .multiturn import build_mtrag_case_input, validate_mtrag_case
from ..evidence.history_evidence import POLICY, USER_TEMPLATE, digest, target_fingerprint


def first_conversations(rows, count=10):
    if type(count) is not int or count < 1:
        raise ValueError('Conversation count must be positive')
    groups = {}
    for index, row in enumerate(rows, 1):
        ident = row.get('id')
        if not isinstance(ident, str) or not ident:
            raise ValueError('Prepared record lacks its actual conversation identifier')
        groups.setdefault(ident, []).append((index, row))
    return list(groups.items())[:count]


def reconstruct_vector(row, raw, system_prompt, source):
    """Return a proof only after exact answer, passages, user history and hash checks."""
    if (raw.get('answer') != row['answer'] or raw.get('question') != row['question'] or
            raw.get('task_id') != row['task_id'] or
            raw.get('user_history') != [m['content'] for m in row['history'] if m['role'] == 'user'] + [row['question']]):
        raise ValueError('Original Vector execution identity/answer/history mismatch')
    passages = raw.get('retrieved_passages', [])
    if [(p['id'], p['text']) for p in passages] != [(p['id'], p['text']) for p in row['selected_passages']]:
        raise ValueError('Original Vector selected passages differ')
    if raw.get('generation_config', {}).get('prompt_schema') != 2:
        raise ValueError('Original execution does not use verified schema 2')
    clean = lambda s: re.sub(r'\x00+', ' ', s)
    previous = [{'turn': i, 'question': clean(s)} for i, s in enumerate(raw['user_history'][:-1], 1)]
    evidence = [{'label': f'[{i}]', 'id': p['id'],
        'kind': 'summary' if p.get('metadata', {}).get('kind') == 'summary' else 'passage',
        'title': clean(p.get('title', '')), 'text': clean(p['text'])} for i, p in enumerate(passages, 1)]
    content = USER_TEMPLATE.format(history=json.dumps(previous, ensure_ascii=False, indent=2),
        current=json.dumps({'turn': raw['turn'], 'question': clean(raw['question'])}, ensure_ascii=False, indent=2),
        rewritten=json.dumps(clean(raw['rewritten_query']), ensure_ascii=False),
        evidence=json.dumps(evidence, ensure_ascii=False, indent=2))
    messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': content}]
    saved = raw.get('generation', {}).get('wire_messages_sha256')
    if not saved or digest(messages) != saved:
        raise ValueError('Original Vector wire_messages_sha256 does not match reconstruction')
    return {'kind': 'qwen_user_history_v2', 'target_fingerprint': target_fingerprint(row),
        'messages': messages, 'recorded_messages_sha256': saved,
        'system_prompt_sha256': hashlib.sha256(system_prompt.encode()).hexdigest(),
        'rewritten_query': raw['rewritten_query'], 'source': source}


def prepare(input_path, output, generation_root, prompt_source, count=10):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new preparation directory; historical results are read only')
    rows = json.loads(Path(input_path).read_text())
    groups = first_conversations(rows, count)
    # Read literal prompt constants, never execute upstream code or load a model.
    constants = {node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(Path(prompt_source).read_text()).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ('ANSWER_SYSTEM_PROMPT', 'ANSWER_USER_TEMPLATE')}
    if constants.get('ANSWER_USER_TEMPLATE') != USER_TEMPLATE:
        raise ValueError('Original prompt template differs; exposure must remain unknown until independently audited')
    original = {}
    for path in Path(generation_root).glob('*/results.jsonl'):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            record = json.loads(line)
            if record['task_id'] in original:
                raise ValueError('Ambiguous original execution: duplicate task ID')
            original[record['task_id']] = (record, {'file': str(path.resolve()), 'line': line_number,
                'sha256': file_hash, 'prompt_source': str(Path(prompt_source).resolve()),
                'prompt_source_sha256': hashlib.sha256(Path(prompt_source).read_bytes()).hexdigest()})
    manifest, entries, cases = [], {}, []
    for conversation_order, (ident, targets) in enumerate(groups, 1):
        items = []
        for order, row in targets:
            missing, proof = [], None
            try:
                raw, source = original[row['task_id']]
                proof = reconstruct_vector(row, raw, constants['ANSWER_SYSTEM_PROMPT'], source)
            except (KeyError, ValueError) as error:
                missing.append(str(error))
            entries[row['case_id']] = {'generator_history_evidence': proof}
            case = build_mtrag_case_input(dict(row, generator_history_evidence=proof))
            validate_mtrag_case(case)
            cases.append(case)
            items.append({'case_id': row['case_id'], 'task_id': row['task_id'], 'target_turn': row['turn'],
                'dataset_record_order': order, 'preceding_history_messages': len(row.get('history') or []),
                'retrieved_count': len(row.get('retrieved_documents') or []),
                'selected_count': len(row.get('selected_passages') or []),
                'retrieval_status': case['trace_status']['retrieved_candidates'],
                'selection_status': case['trace_status']['generation_context'],
                'history_exposure': case['history_evidence']['counts'],
                'exposure_complete': case['history_evidence']['exposure_complete'],
                'prompt_hash_verified': proof is not None, 'missing_or_ambiguous': missing})
        manifest.append({'conversation_id': ident, 'conversation_order': conversation_order,
            'first_dataset_record_order': targets[0][0], 'prepared_target_count': len(items),
            'multiple_targets': len(items) > 1, 'targets': items})
    selected = [c['case_id'] for c in cases]
    write_json(output / 'conversation_manifest.json', {'policy': POLICY, 'inference_performed': False,
        'input': str(Path(input_path).resolve()), 'input_sha256': hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        'selection': 'First distinct conversation IDs in prepared dataset order; all existing designated targets preserved',
        'conversation_count': len(groups), 'case_count': len(cases), 'case_ids': selected,
        'conversations_without_prepared_targets': [],
        'absence_scope': 'Conversations are enumerated from Failure_data only; no targets are invented from other datasets.',
        'conversations': manifest})
    write_json(output / 'history_evidence.json', {'policy': POLICY, 'cases': entries})
    write_json(output / 'selected_case_ids.json', selected)
    write_json(output / 'classifier_inputs.json', cases)
    return manifest, cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generation-root', type=Path, required=True)
    parser.add_argument('--prompt-source', type=Path, required=True)
    parser.add_argument('--conversations', type=int, default=10)
    args = parser.parse_args(argv)
    manifest, cases = prepare(args.input, args.output, args.generation_root, args.prompt_source, args.conversations)
    print(f'Prepared {len(manifest)} distinct conversations / {len(cases)} existing targets offline. No inference.')


if __name__ == '__main__':
    main()
