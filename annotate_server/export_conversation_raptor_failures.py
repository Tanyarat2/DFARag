"""Export saved Conversation_Raptor failure turns in the archived Failure_data schema.

No model calls. Source data and Bin are read-only; existing outputs are refused.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from build_failure_data import build, file_info, history_for
from failure_taxonomy import DEFINITIONS
from make_result_review import ANNOTATORS, ROOT, read_annotations
from validate_failure_data import check_keys

RUN = 'Conversation_Raptor'


def dumps(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def prepare(root):
    root = Path(root).resolve()
    generations, experiments = defaultdict(list), defaultdict(list)
    watched = {}

    def watch(path):
        info = file_info(path, root)
        watched.setdefault(info['file'], info)
        return info

    work = root / 'judge_run/runs' / RUN
    for path in [work / 'input.json', work / 'out.mtrag.json', root / 'judge_run/gold_support.json',
                 root / 'annotate_server/conversation_numbers.json',
                 *sorted((root / 'Annotate_result/Raptor').glob(f'annotations_{RUN}_*.json'))]:
        watch(path)

    path = root / 'dataset/multi-turn2/Raptor.jsonl'
    source = {**watch(path), 'rag_name': 'Raptor'}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            raw = json.loads(line)
            turn = {**raw, 'dataset_turn': raw['turn'], 'passages': raw['retrieved_passages']}
            generations[(raw['conversation_id'], str(raw['turn']))].append((source, turn))

    # Imported convos turns keep their own exact original generation context.
    folders = [folder for folder in (root / 'conversation/raptor', root / 'Bin/conversation/raptor')
               if folder.is_dir()]
    for folder in folders:
        path = folder / 'conversation_raptor.json'
        if path.is_file():
            export = json.loads(path.read_text(encoding='utf-8-sig'))
            source = {**watch(path), 'rag_name': export['rag_name']}
            for conversation in export['conversations']:
                for turn in conversation['turns']:
                    generations[(conversation['id'], str(turn['dataset_turn']))].append((source, turn))
        for filename in ('candidates.jsonl', 'reranked.jsonl'):
            for path in sorted(folder.rglob(filename)):
                source = watch(path)
                for line in path.read_text(encoding='utf-8-sig').splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record['method'].casefold() != 'raptor':
                        raise ValueError('Unexpected retrieval backend: ' + str(path))
                    item = {'source': source, 'record': record}
                    for rag in ('raptor', 'Raptor'):
                        experiments[(filename, rag, record['domain'], record['task_id'])].append(item)

    methods, manifest = build(root, runs={'Raptor': RUN}, generations=generations, experiments=experiments)
    rows = methods['Raptor']
    inputs = {r['id']: r for r in json.loads((work / 'input.json').read_text(encoding='utf-8'))}
    judged = {r['id']: r for r in json.loads((work / 'out.mtrag.json').read_text(encoding='utf-8'))}
    profiles, warnings = read_annotations(root / 'Annotate_result/Raptor', RUN)
    if warnings:
        raise ValueError('; '.join(warnings))
    template = root / 'Bin/Failure_data/Raptor.json'
    schema = set(json.loads(template.read_text(encoding='utf-8'))[0])
    watch(template)
    if len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate exported turns')
    for row in rows:
        key = row['id'] + '#' + str(row['turn'])
        source = inputs[row['id']]
        expected = {k: source[k] for k in ('conversation', 'ground_truth_answers', 'contexts',
                                         'answerability', 'histories', 'metadata') if k in source}
        if judged[row['id']]['input'] != expected:
            raise ValueError('Judge input mismatch: ' + key)
        if row['judge_evaluation']['label'] != 'incorrect':
            raise ValueError('Selected turn is not saved judge-incorrect: ' + key)
        # For this requested snapshot every retained reviewer decision must
        # actually carry an E label; do not silently export disputed exclusions.
        for name in ANNOTATORS:
            decision = profiles[name][key]
            codes = set(decision.get('failure_types') or [decision.get('failure_type')])
            if not codes or not codes <= set(DEFINITIONS):
                raise ValueError('Retained turn lacks error labels from ' + name + ': ' + key)
        check_keys(row)
        history, current = history_for(source['conversation'], row['turn'])
        if (set(row) != schema or row['history'] != history or row['conversation'] != history + current
                or row['contexts'] != source['contexts'][row['turn'] - 1]
                or [p['text'] for p in row['selected_passages']] != row['contexts']
                or row['generation_trace']['status'] != 'exact_match'
                or row['gold_support']['status'] != 'available'
                or row['retrieved_documents'] is None or row['reranking_experiment'] is None):
            raise ValueError('Evidence validation failed: ' + key)
        for field in ('retrieval_experiment', 'reranking_experiment'):
            record = row[field]['record']
            if (record['task_id'] != row['task_id'] or record['domain'] != row['domain']
                    or record['question'].strip() != row['question'].strip()):
                raise ValueError('Retrieval identity mismatch: ' + key)

    exported = {r['id'] + '#' + str(r['turn']) for r in rows}
    numbers = json.loads((root / 'annotate_server/conversation_numbers.json').read_text(encoding='utf-8'))
    manifest['dataset'] = 'Conversation_'
    manifest['run'] = RUN
    manifest['format_reference'] = file_info(template, root)
    manifest['selection_verified'] = 'All exported turns have saved incorrect judge labels and E1-E16 labels from PS, KH and WN; none of these decisions is excluded or not_a_failure.'
    manifest['skipped_annotated_turns'] = []
    for key in sorted(set.union(*(set(p) for p in profiles.values())) - exported):
        cid, turn = key.rsplit('#', 1)
        codes = [set(profiles[name].get(key, {}).get('failure_types') or []) for name in ANNOTATORS]
        reason = ('All annotators selected not_a_failure' if all(c == {'not_a_failure'} for c in codes)
                  else 'All annotators selected excluded' if all(c == {'excluded'} for c in codes)
                  else 'Missing or undecided annotation')
        manifest['skipped_annotated_turns'].append({'id': cid, 'conversation_number': numbers[cid],
                                                  'turn': int(turn), 'reason': reason})
    manifest['methods']['Raptor']['retained_conversations'] = len({r['id'] for r in rows})
    manifest['methods']['Raptor']['saved_undecided_turns'] = sum(
        item['reason'] == 'Missing or undecided annotation' for item in manifest['skipped_annotated_turns'])
    manifest['sources'] = list(watched.values())
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'Failure_data')
    args = parser.parse_args()
    output = args.output.resolve()
    if any((output / name).exists() for name in ('Raptor.json', 'manifest.json', 'README.md')):
        raise SystemExit('Output already exists; choose a new --output directory to preserve the snapshot.')
    rows, manifest = prepare(args.root)
    for source in manifest['sources']:
        if file_info(args.root.resolve() / source['file'], args.root.resolve()) != source:
            raise SystemExit('Source changed during export: ' + source['file'])
    payload = dumps(rows)
    manifest['methods']['Raptor']['output'] = {'file': 'Raptor.json', 'sha256': hashlib.sha256(payload).hexdigest()}
    counts = manifest['methods']['Raptor']
    readme = (f'# Conversation Raptor failure data\n\n'
              f'`Raptor.json` contains {len(rows)} turns from {counts["retained_conversations"]} conversations in `{RUN}`, '
              'using the same record schema as `Bin/Failure_data/Raptor.json`.\n\n'
              'Every exported turn has a saved incorrect judge result and E1–E16 labels from all three annotators '
              '(PS, KH and WN). Excluded, Not a failure and undecided turns are omitted. '
              'Annotation identities, labels, notes and flags are not included in the records.\n\n'
              'Answers, history, selected context, gold evidence, saved judge results and matched retrieval/reranking '
              'records are preserved. Generated turns use `dataset/multi-turn2/Raptor.jsonl`; imported original turns '
              'use their exact archived generation context. Retrieve and selected context remain separate. '
              'History ends at the exported turn; no later messages are included.\n\n'
              '`manifest.json` records source/output hashes, counts and skipped annotated turns. '
              'No judge, retrieval or generation calls were made. `Bin` and all sources were read without modification.\n\n'
              'To make another snapshot, use a new output folder:\n\n'
              '```powershell\npython -B annotate_server/export_conversation_raptor_failures.py --output Failure_data_new\n```\n')
    output.mkdir(parents=True, exist_ok=True)
    for name, content in [('Raptor.json', payload), ('manifest.json', dumps(manifest)), ('README.md', readme.encode('utf-8'))]:
        path = output / name
        if path.exists():
            raise SystemExit('Output appeared during export: ' + str(path))
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_bytes(content)
        temporary.replace(path)
    print(f'Created {output / "Raptor.json"}: {len(rows)} turns / {counts["retained_conversations"]} conversations; '
          f'{counts["removed_turns"]} rejected turns and {counts["saved_undecided_turns"]} undecided turns omitted.')


if __name__ == '__main__':
    main()
