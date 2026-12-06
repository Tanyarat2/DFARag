"""Validate the RAG-only failure snapshot, selection, evidence and source hashes."""
import argparse
import hashlib
import json
from pathlib import Path

from tools.build_failure_data import build, file_info, history_for
from run_catalog import ROOT, dataset_for_run

FORBIDDEN = {'annotator', 'annotations', 'failure_type', 'failure_types',
             'failure_taxonomy', 'legacy_failure_types', 'human_label',
             'human_score_band', 'review_complete', 'flagged_for_review',
             'gold_assessment', 'gold_notes', 'annotation_versions', 'notes', 'evidence'}


def check_keys(value):
    if isinstance(value, dict):
        if FORBIDDEN.intersection(value):
            raise ValueError('Human annotation fields in export: ' + ', '.join(sorted(FORBIDDEN.intersection(value))))
        for child in value.values():
            check_keys(child)
    elif isinstance(value, list):
        for child in value:
            check_keys(child)


def validate(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('dataset') != 'RAG' or manifest.get('schema_version') != 3:
        raise ValueError('Failure_data must use the RAG-only schema version 3')
    if manifest.get('human_annotations_in_records') is not False:
        raise ValueError('Export must exclude human annotation content')
    for source in manifest['sources']:
        if file_info(root / source['file'], root) != source:
            raise ValueError('Source changed since export: ' + source['file'])
    expected, current = build(root, methods=manifest['selected_methods'])
    if current['sources'] != manifest['sources']:
        raise ValueError('Source inventory differs from the saved RAG snapshot')
    actual_files = {p.name for p in output.glob('*.json')} - {'manifest.json'}
    if actual_files != {name + '.json' for name in expected}:
        raise ValueError('Output contains missing, stale, or non-RAG method files')
    total = 0
    for method, original in expected.items():
        info = manifest['methods'][method]['output']
        path = output / info['file']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != info['sha256']:
            raise ValueError('Output checksum mismatch: ' + path.name)
        rows = json.loads(raw)
        if rows != original:
            raise ValueError('Export differs from exact reviewed RAG source records: ' + method)
        if len({r['case_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate failure turns: ' + method)
        for row in rows:
            check_keys(row)
            if row['dataset'] != 'RAG' or dataset_for_run(row['run']) != 'RAG':
                raise ValueError('Historical dataset in failure records')
            if row['judge_evaluation']['label'] != 'incorrect':
                raise ValueError('Exported turn is not judge-incorrect')
            if row['id'] != row['conversation_id']:
                raise ValueError('Conversation identifier mismatch')
            native = row['generation_trace']['turn']
            if (row['retrieved_documents'] != native['candidates']
                    or row['original_retrieved_candidates'] != native['candidates']
                    or row['selected_passages'] != native['selected_passages']
                    or row['contexts'] != [p['text'] for p in native['selected_passages']]
                    or row['generation_history'] != native.get('answer_history')
                    or row['reranker'] != native.get('reranker')):
                raise ValueError('Native retrieval/generation evidence changed')
            history, messages = history_for(row['conversation'], row['turn'])
            if history != row['history'] or messages[-1]['content'] != row['answer']:
                raise ValueError('History boundary or current answer mismatch')
            if row['gold_support']['status'] != 'available' or row['gold_documents'] != row['gold_support']['documents']:
                raise ValueError('Gold evidence missing or changed')
        total += len(rows)
        print(f'{method}: verified {len(rows)} RAG failure turns, exact native evidence and no annotation fields')
    for name, summary in current['methods'].items():
        saved = {k: v for k, v in manifest['methods'][name].items() if k != 'output'}
        if summary != saved:
            raise ValueError('Selection counts mismatch: ' + name)
    print(f'PASS: {total} reviewed RAG failures; cohort, hashes, histories, original candidates/reranking and gold verified')
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'Failure_data')
    args = parser.parse_args()
    validate(args.root, args.output)


if __name__ == '__main__':
    main()
