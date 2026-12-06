"""Replace Failure_data/Raptor.json from current Raptor annotations and judge output.

Uses saved project data only. No model, retrieval, or generation calls are made.
"""
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

from build_failure_data import (build, file_info, history_for, retained_keys)
from failure_taxonomy import DEFINITIONS
from make_annotation import load_input_records, load_output, find_turn
from make_result_review import ANNOTATORS, ROOT, read_annotations
from validate_failure_data import check_keys

RUN = 'Raptor'


def dumps(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def native_indexes(root, dataset_file):
    generations, experiments = defaultdict(list), defaultdict(list)
    source = {**file_info(dataset_file, root), 'rag_name': 'raptor'}
    for number, line in enumerate(dataset_file.read_text(encoding='utf-8-sig').split('\n'), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        cid, dataset_turn = record['conversation_id'], str(record['dataset_turn'])
        generation = {'question': record['raw_user_query'], 'answer': record['answer'],
                      'passages': record['selected_passages']}
        generations[(cid, dataset_turn)].append((source, generation))
        # Keep the source row intact; add the normalized question alias used by
        # the existing failure-data schema and matchers.
        native_record = {**record, 'method': 'raptor',
                         'question': record['raw_user_query'],
                         'inference_stage': 'native_multi_turn3'}
        item = {'source': source, 'record': native_record}
        for filename in ('candidates.jsonl', 'reranked.jsonl'):
            experiments[(filename, 'raptor', record['domain'], record['task_id'])].append(item)
    return generations, experiments


def prepare(root=ROOT):
    root = Path(root).resolve()
    output_file = root / 'Failure_data/Raptor.json'
    old_schema = set(json.loads(output_file.read_text(encoding='utf-8-sig'))[0])
    dataset_file = root / 'dataset/multi-turn3/raptor.jsonl'
    generations, experiments = native_indexes(root, dataset_file)
    methods, manifest = build(root, runs={'Raptor': RUN},
                              generations=generations, experiments=experiments)
    profiles, warnings = read_annotations(root / 'Annotate_result/Raptor', RUN)
    if warnings:
        raise ValueError('; '.join(warnings))
    inputs = load_input_records(root / 'judge_run/runs/Raptor')
    judged, _judge_file = load_output(root / 'judge_run/runs/Raptor', 'mtrag')
    rows = [row for row in methods['Raptor'] if row['judge_evaluation'].get('label') == 'incorrect']
    if not rows:
        raise ValueError('No fully reviewed, judge-incorrect Raptor turns were found.')
    if len({row['case_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate exported turns')

    for row in rows:
        key = row['id'] + '#' + str(row['turn'])
        if set(row) != old_schema:
            raise ValueError('Output schema differs from existing Failure_data/Raptor.json: ' + key)
        if any(key not in profiles[name] for name in ANNOTATORS):
            raise ValueError('Turn lacks a saved decision from every annotator: ' + key)
        if row['judge_evaluation'].get('label') != 'incorrect':
            raise ValueError('Selected turn is not judge-incorrect: ' + key)
        source = inputs[row['id']]
        history, current = history_for(source['conversation'], row['turn'])
        if (row['history'] != history or row['conversation'] != history + current or
                row['answer'] != current[-1]['content'] or
                row['gold'] != source['ground_truth_answers'][row['turn'] - 1] or
                row['contexts'] != source['contexts'][row['turn'] - 1] or
                row['generation_trace']['status'] != 'exact_match' or
                row['gold_support']['status'] != 'available' or
                len(row['retrieved_documents'] or []) != 20 or
                len(row['selected_passages'] or []) != 5):
            raise ValueError('Evidence validation failed: ' + key)
        check_keys(row)

    # Only turns with three saved decisions are eligible; the existing builder
    # drops unanimous Not-a-failure / Excluded outcomes before this judge filter.
    retained, removed = retained_keys(profiles)
    wrong = {row['id'] + '#' + str(row['turn']) for row in rows}
    if wrong != {key for key in retained
                 if (find_turn(judged.get(key.rsplit('#', 1)[0]),
                               int(key.rsplit('#', 1)[1])) or {}).get('label') == 'incorrect'}:
        raise ValueError('Exported turn set does not match saved annotation and judge filters.')

    summary = manifest['methods']['Raptor']
    summary['reviewed_turns'] = len(retained) + len(removed)
    summary['removed_turns'] = len(removed)
    summary['retained_turns'] = len(rows)
    summary['retained_conversations'] = len({row['id'] for row in rows})
    summary['incorrect_judge_turns'] = len(rows)
    summary['gold_status'] = {'available': len(rows)}
    summary['gold_document_count'] = sum(len(row['gold_documents']) for row in rows)
    summary['generation_trace_matches'] = len(rows)
    summary['retrieval_experiment_matches'] = len(rows)
    summary['reranking_experiment_matches'] = len(rows)
    summary['candidate_counts'] = sorted({len(row['retrieved_documents']) for row in rows})
    summary['selected_context_counts'] = sorted({len(row['selected_passages']) for row in rows})
    manifest['dataset'] = 'RAG'
    manifest['run'] = RUN
    manifest['selection'] = ('Turns from Annotate_result/Raptor with saved decisions from PS, KH and WN, '
                             'judge label incorrect, and not unanimously dismissed as Not a failure/Excluded.')
    manifest['retrieval_policy'] = ('Retrieved candidates, reranking scores and selected passages are taken from '
                                    'the exact matching native Raptor record in dataset/multi-turn3/raptor.jsonl; '
                                    'no new retrieval or reranking was performed.')
    source_info = file_info(dataset_file, root)
    manifest['sources'].append(source_info)
    manifest['sources'] = list({item['file']: item for item in manifest['sources']}.values())
    manifest['methods']['Raptor']['source_record_file'] = source_info['file']
    return rows, manifest


def replace(root=ROOT):
    root = Path(root).resolve()
    output = root / 'Failure_data'
    rows, manifest = prepare(root)
    payload = dumps(rows)
    manifest['methods']['Raptor']['output'] = {
        'file': 'Raptor.json', 'sha256': hashlib.sha256(payload).hexdigest()}
    output.mkdir(parents=True, exist_ok=True)

    backup = root / 'outputs' / ('raptor_failure_data_backup_' +
                                  datetime.now().strftime('%Y%m%d_%H%M%S'))
    backup.mkdir(parents=True, exist_ok=False)
    backed_up = []
    for name in ('Raptor.json', 'manifest.json', 'README.md'):
        old = output / name
        if old.is_file():
            shutil.copy2(old, backup / name)
            backed_up.append(name)
    manifest['replaced_snapshot_backup'] = {
        'directory': backup.relative_to(root).as_posix(), 'files': backed_up}

    readme = (f'# Raptor failure data\n\n'
              f'`Raptor.json` contains {len(rows)} judge-incorrect turns from '
              f'{manifest["methods"]["Raptor"]["retained_conversations"]} conversations in `judge_run/runs/Raptor`. '
              'Turns must have saved decisions from PS, KH and WN in `Annotate_result/Raptor`; unanimous '
              'Not a failure / Excluded turns are omitted. Human annotation fields are not copied into records.\n\n'
              'Answers, prior history, selected context, gold evidence and the original judge result are retained. '
              'Retrieved candidates, reranker scores and selected passages come from the exact matching native '
              '`dataset/multi-turn3/raptor.jsonl` record. No judge, retrieval or generation calls were made.\n\n'
              '`manifest.json` records source hashes, selection counts, backup location and output hash.\n\n'
              'Regenerate this snapshot with `python -B annotate_server/export_raptor_failure_data.py`.\n')
    for name, content in [('Raptor.json', payload),
                          ('manifest.json', dumps(manifest)),
                          ('README.md', readme.encode('utf-8'))]:
        temporary = output / (name + '.tmp')
        temporary.write_bytes(content)
        temporary.replace(output / name)
    print(f'Replaced {output / "Raptor.json"}: {len(rows)} turns / '
          f'{manifest["methods"]["Raptor"]["retained_conversations"]} conversations; '
          f'backup: {backup}')


if __name__ == '__main__':
    replace()
