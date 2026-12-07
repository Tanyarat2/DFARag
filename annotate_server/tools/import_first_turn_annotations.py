"""Import original first-turn decisions into C runs only when the evidence matches.

Run with --apply to write C exports and initial live-run saves. Source convos
exports and existing C decisions are preserved. The default is a dry run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from annotation_store import AnnotationStore, FIELDS, validate_changes
from make_annotation import turn_texts
from make_result_review import ANNOTATORS, LEGACY_RUNS, ROOT, RUNS, labelled, read_annotations
from result_store import ResultStore


def first_turn_matches(source, target):
    """An ID alone cannot identify which generated answer a person labelled."""
    first = turn_texts(source['conversation'])[:1]
    if not first or first != turn_texts(target['conversation'])[:1]:
        return False
    return all(source.get(field, [])[:1] == target.get(field, [])[:1]
               for field in ('contexts', 'ground_truth_answers', 'answerability', 'histories'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def payload(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def plan_import(results, runs):
    results, runs = Path(results), Path(runs)
    store = AnnotationStore(runs)
    numbers = read_json(ROOT / 'annotate_server' / 'conversation_numbers.json')
    writes, sources, summary, skipped, conflicts = [], {}, {}, [], []
    for method, target_run in RUNS.items():
        source_run = LEGACY_RUNS[method]
        source_folder, target_folder = runs / source_run, runs / target_run
        inputs = {row['id']: row for row in read_json(target_folder / 'input.json')}
        source_output = read_json(source_folder / 'out.mtrag.json')
        first_wrong = {row['id']: row['input'] for row in source_output
                       if next((turn for turn in row['evaluation']['turn_evaluations']
                                if turn['turn'] == 1), {}).get('label') == 'incorrect'}
        original, warnings = read_annotations(results / method, source_run)
        if warnings:
            raise ValueError('; '.join(warnings))
        existing, warnings = read_annotations(results / method, target_run)
        if warnings:
            raise ValueError('; '.join(warnings))
        summary[method] = {}
        for name in ANNOTATORS:
            exported = dict(existing[name])
            live_path = store.path(target_run, name)
            live = store.read(target_run, name)
            exports_added = live_added = 0
            for key, record in original[name].items():
                if record['turn'] != 1 or record['id'] not in first_wrong or not labelled(record):
                    continue
                cid = record['id']
                if cid not in inputs or not first_turn_matches(first_wrong[cid], inputs[cid]):
                    skipped.append({'method': method, 'annotator': name, 'id': cid,
                                    'conversation_number': numbers[cid], 'turn': 1,
                                    'reason': 'C input has different first-turn answer or evidence.'})
                    continue
                copied = dict(record, conversation_number=numbers[cid])
                if key not in exported:
                    exported[key] = copied
                    exports_added += 1
                elif exported[key] != copied:
                    conflicts.append({'method': method, 'annotator': name, 'key': key, 'source': 'exports'})
                entry = {field: value for field, value in copied.items() if field in FIELDS}
                validate_changes({key: entry}, {key})
                if key not in live['annotations']:
                    live['annotations'][key] = entry
                    live_added += 1
                elif live['annotations'][key] != entry:
                    conflicts.append({'method': method, 'annotator': name, 'key': key, 'source': 'live'})
            target = results / method / f'annotations_{target_run}_{name}.json'
            if exports_added:
                writes.append((target, payload(list(exported.values()))))
            if live_added:
                live['updated_at'] = datetime.now(timezone.utc).isoformat()
                writes.append((live_path, payload(live)))
            summary[method][name] = {'exports_added': exports_added, 'live_added': live_added,
                                     'exports_total': len(exported)}
        for path in [source_folder / 'out.mtrag.json', target_folder / 'input.json',
                     *(results / method).glob(f'annotations_{source_run}_*.json')]:
            sources[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return writes, {'selection': 'Saved decisions on original first-turn incorrect conversations; exact first-turn question, answer, gold, context and answerability match required.',
                    'summary': summary, 'skipped': skipped, 'preserved_conflicts': conflicts,
                    'source_hashes': sources,
                    'target_hashes': {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                      if path.exists() else None for path, _ in writes}}


def apply_import(writes, report, results):
    if not writes:
        return
    # Check every source before the first mutation; never overwrite edited C decisions.
    for filename, expected in report['source_hashes'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Source changed during import: ' + filename)
    for filename, expected in report['target_hashes'].items():
        path = Path(filename)
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if current != expected:
            raise RuntimeError('C annotation changed during import: ' + filename)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = Path(results) / '.review_backups' / ('first_turn_import_' + stamp)
    originals = {path: path.read_bytes() if path.exists() else None for path, _ in writes}
    for path, raw in originals.items():
        if raw is not None:
            target = (backup / 'live' / path.parent.parent.name / path.name
                      if path.parent.name == 'annotations' else
                      backup / 'exports' / path.parent.name / path.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            ResultStore._atomic(target, raw)
    for path, raw in writes:
        if (path.read_bytes() if path.exists() else None) != originals[path]:
            raise RuntimeError('C annotation changed during import: ' + str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        ResultStore._atomic(path, raw)
    ResultStore._atomic(Path(results) / 'C_first_turn_annotation_import.json', payload(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'Annotate_result')
    parser.add_argument('--runs', type=Path, default=ROOT / 'judge_run/runs')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    writes, report = plan_import(args.results, args.runs)
    print(json.dumps({key: report[key] for key in ('summary', 'skipped', 'preserved_conflicts')}, indent=2))
    if args.apply:
        apply_import(writes, report, args.results)
        print(f'Imported decisions into {len(writes)} C export/live files.')
    else:
        print('Dry run only. Pass --apply to write.')


if __name__ == '__main__':
    main()
