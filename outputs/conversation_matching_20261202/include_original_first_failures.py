"""Copy missing first-turn incorrect convos records into C runs, without judging."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'judge_run' / 'runs'
BACKUP = Path(__file__).resolve().parent / 'before_first_turn_import'
REGISTRY = json.loads((ROOT / 'annotate_server/conversation_numbers.json').read_text(encoding='utf-8'))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_input(record):
    return {key: value for key, value in record.items() if key != 'id'}


def first_turn(record):
    return next(turn for turn in record['evaluation']['turn_evaluations'] if turn['turn'] == 1)


def write_json(path, value):
    reference = BACKUP / path.parent.name / path.name
    if not reference.exists():
        reference = path
    match = re.search(r'^([ ]+)\{', reference.read_text(encoding='utf-8'), re.M) if reference.exists() else None
    indent = len(match.group(1)) if match else 2
    payload = (json.dumps(value, ensure_ascii=False, indent=indent) + '\n').encode('utf-8')
    temporary = path.with_name(path.name + '.import-tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)


def prepare(rag):
    folder = RUNS / f'C_{rag}_q3_32b'
    old_folder = RUNS / f'convos_{rag.lower()}_q3_32b'
    inputs = load(folder / 'input.json')
    indexed = {row['id']: row for row in inputs}
    assert len(indexed) == len(inputs)
    old_inputs = {row['id']: row for row in load(old_folder / 'input.json')}
    old_outputs = load(old_folder / 'out.mtrag.json')
    additions = [row for row in old_outputs
                 if first_turn(row)['label'] == 'incorrect' and row['id'] not in indexed]
    additions.sort(key=lambda row: int(REGISTRY[row['id']][1:]))
    for row in additions:
        assert row['input'] == source_input(old_inputs[row['id']])
        assert row['id'] in REGISTRY
        assert [turn['turn'] for turn in row['evaluation']['turn_evaluations']] == list(
            range(1, sum(message['role'] == 'assistant' for message in row['input']['conversation']) + 1))
    candidates = []
    for path in [folder / 'out.mtrag.json', *sorted(folder.glob('out.mtrag.recovery_*.json'))]:
        if not path.exists():
            continue
        rows = load(path)
        ids = {row['id'] for row in rows}
        assert len(ids) == len(rows), path
        assert ids <= indexed.keys(), path
        assert all(row['input'] == source_input(indexed[row['id']]) for row in rows), path
        rank = (sum(len(row['evaluation']['turn_evaluations']) for row in rows), len(rows), path.name)
        candidates.append((rank, path, rows))
    _, best_path, best = max(candidates, key=lambda item: item[0])
    best_index = {row['id']: row for row in best}
    canonical = folder / 'out.mtrag.json'
    if canonical.exists():
        # Existing published judgments must survive exactly, including provenance.
        assert all(best_index.get(row['id']) == row for row in load(canonical))
    assert not ({row['id'] for row in additions} & best_index.keys())
    merged_inputs = inputs + [old_inputs[row['id']] for row in additions]
    merged_index = {row['id']: row for row in merged_inputs}
    merged_outputs = best + additions
    assert all(row['input'] == source_input(merged_index[row['id']]) for row in merged_outputs)
    manifest = {
        'schema': 1,
        'selection': 'Missing conversations whose saved convos first-turn label is incorrect; preserve each original threshold and all original turns.',
        'run': folder.name,
        'source_run': old_folder.name,
        'input_before_count': len(inputs),
        'input_after_count': len(merged_inputs),
        'output_after_count': len(merged_outputs),
        'existing_judge_source': best_path.relative_to(ROOT).as_posix(),
        'existing_judge_source_sha256': digest(best_path),
        'source_input_sha256': digest(old_folder / 'input.json'),
        'source_output_sha256': digest(old_folder / 'out.mtrag.json'),
        'number_registry': 'annotate_server/conversation_numbers.json',
        'number_registry_sha256': digest(ROOT / 'annotate_server/conversation_numbers.json'),
        'records': [{'id': row['id'], 'conversation_number': REGISTRY[row['id']],
                     'first_turn_label': first_turn(row)['label'],
                     'first_turn_score': first_turn(row)['scores']['conditioned_score'],
                     'original_threshold': row['judge']['thresholds']['mtrag']}
                    for row in additions],
        'missing_judge_ids': sorted(set(merged_index) - {row['id'] for row in merged_outputs}),
    }
    watched = {path: digest(path) for path in [folder / 'input.json', old_folder / 'input.json',
                                              old_folder / 'out.mtrag.json',
                                              *[item[1] for item in candidates]]}
    return folder, merged_inputs, merged_outputs, manifest, watched


plans = [prepare(rag) for rag in ['HippoRag', 'Raptor', 'SelfRAG', 'Vector']]
for folder, inputs, outputs, manifest, watched in plans:
    print(folder.name, 'add', len(manifest['records']), 'input', len(inputs),
          'judged', len(outputs), 'missing', manifest['missing_judge_ids'], flush=True)

if '--apply' not in sys.argv:
    print('Dry run only. Pass --apply to write.')
    raise SystemExit(0)

# Preflight all methods before writing; keep byte-for-byte backups outside runs/.
assert not BACKUP.exists(), 'Backup already exists; inspect before reapplying.'
for _, _, _, _, watched in plans:
    for path, expected in watched.items():
        assert digest(path) == expected, f'Source changed during preparation: {path}'
for folder, _, _, _, _ in plans:
    backup = BACKUP / folder.name
    backup.mkdir(parents=True)
    for filename in ['input.json', 'out.mtrag.json']:
        original = folder / filename
        if original.exists():
            (backup / filename).write_bytes(original.read_bytes())
for folder, inputs, outputs, manifest, _ in plans:
    write_json(folder / 'input.json', inputs)
    write_json(folder / 'out.mtrag.json', outputs)
    manifest['merged_input_sha256'] = digest(folder / 'input.json')
    manifest['merged_output_sha256'] = digest(folder / 'out.mtrag.json')
    write_json(folder / 'imported_first_turn_failures.json', manifest)
print('Imported original conversations and saved evaluations; no model calls.')
