"""Merge saved first-turn failures into Conversation runs, without model calls.

Preview: python -B annotate_server/manage.py merge-conversations
Apply:   python -B annotate_server/manage.py merge-conversations --apply
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from annotation_store import ANNOTATORS, FIELDS, validate_changes
from tools.import_first_turn_annotations import first_turn_matches
from make_annotation import output_paths, turn_texts
from make_result_review import CONVERSATION_RUNS, LEGACY_RUNS, ROOT, labelled, read_annotations
from result_store import ResultStore


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def index(rows, description):
    if not isinstance(rows, list):
        raise ValueError(description + ' must be a JSON array.')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or row['id'] in result:
            raise ValueError('Invalid or duplicate conversation ID in ' + description)
        result[row['id']] = row
    return result


def input_fields(record):
    return {key: value for key, value in record.items() if key != 'id'}


class MergePlan:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.originals, self.writes = {}, {}
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.backup = self.root / 'judge_run' / '.conversation_import_backups' / stamp
        self.report = {'schema': 1, 'selection': 'Saved convos first-turn label == incorrect; preserve original scores and thresholds.',
                       'backup_directory': self.relative(self.backup), 'methods': {}}

    def relative(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def read(self, path, default=None):
        path = Path(path).resolve()
        if path not in self.originals:
            self.originals[path] = path.read_bytes() if path.exists() else None
        raw = self.originals[path]
        return json.loads(raw.decode('utf-8-sig')) if raw is not None else deepcopy(default)

    def stage(self, path, value):
        path = Path(path).resolve()
        self.relative(path)  # Refuse any destination outside this workspace.
        self.read(path)
        raw = self.originals[path]
        match = re.search(rb'^([ ]+)\{', raw, re.M) if raw else None
        indent = len(match.group(1)) if match else 2
        self.writes[path] = (json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + '\n').encode('utf-8')

    def output(self, folder, inputs):
        candidates = []
        for path in output_paths(folder, 'mtrag'):
            if not path.exists():
                continue
            rows = self.read(path)
            indexed = index(rows, str(path))
            for cid, row in indexed.items():
                if cid not in inputs or row.get('input') != input_fields(inputs[cid]):
                    raise ValueError('Judge output does not match input: ' + str(path) + ' / ' + cid)
                turns = row.get('evaluation', {}).get('turn_evaluations', [])
                expected = list(range(1, len(turn_texts(inputs[cid]['conversation'])) + 1))
                if [turn.get('turn') for turn in turns] != expected:
                    raise ValueError('Judge turn coverage differs from input: ' + str(path) + ' / ' + cid)
            rank = (sum(len(row['evaluation']['turn_evaluations']) for row in rows), len(rows), path.name)
            candidates.append((rank, path, indexed))
        if not candidates:
            return {}, None
        _, path, selected = max(candidates, key=lambda item: item[0])
        canonical = folder / 'out.mtrag.json'
        if canonical.exists():
            # A newer snapshot can add missing judgments, but cannot replace published ones.
            for cid, row in index(self.read(canonical), str(canonical)).items():
                if cid in selected and selected[cid] != row:
                    raise ValueError('Published and recovery judgments disagree: ' + cid)
                selected[cid] = row
        return selected, path

    def annotations(self, folder, run):
        for path in folder.glob('*.json'):
            if path.name.startswith('annotations_' + run + '_'):
                self.read(path)
        profiles, warnings = read_annotations(folder, run)
        if warnings:
            raise ValueError('; '.join(warnings))
        return profiles

    def prepare_method(self, method):
        runs, results = self.root / 'judge_run/runs', self.root / 'Annotate_result'
        run, old_run = CONVERSATION_RUNS[method], LEGACY_RUNS[method]
        folder, old_folder = runs / run, runs / old_run
        input_path, output_path = folder / 'input.json', folder / 'out.mtrag.json'
        original_input = self.read(input_path)
        inputs = index(original_input, str(input_path))
        numbers = self.read(self.root / 'annotate_server/conversation_numbers.json')
        if set(inputs) - numbers.keys():
            raise ValueError('Conversation IDs missing from the shared number registry.')
        existing, judge_source = self.output(folder, inputs)
        judged = dict(existing)
        old_inputs = index(self.read(old_folder / 'input.json'), old_run)
        old_judged = index(self.read(old_folder / 'out.mtrag.json'), old_run + ' judgments')
        first_wrong = {}
        for cid, row in old_judged.items():
            turn = next((turn for turn in row['evaluation']['turn_evaluations'] if turn['turn'] == 1), {})
            if turn.get('label') == 'incorrect':
                if cid not in old_inputs or row['input'] != input_fields(old_inputs[cid]):
                    raise ValueError('Original convos input and judgment differ: ' + cid)
                expected = list(range(1, len(turn_texts(old_inputs[cid]['conversation'])) + 1))
                if [item.get('turn') for item in row['evaluation']['turn_evaluations']] != expected:
                    raise ValueError('Original convos judge turn coverage differs: ' + cid)
                if cid not in numbers:
                    raise ValueError('Original ID missing from the shared number registry: ' + cid)
                first_wrong[cid] = row
        added, conflicts = [], []
        for cid in sorted(first_wrong, key=lambda key: int(numbers[key][1:])):
            original = first_wrong[cid]
            if cid in inputs and inputs[cid] != old_inputs[cid]:
                changed = sorted(key for key in set(inputs[cid]) | set(old_inputs[cid])
                                 if inputs[cid].get(key) != old_inputs[cid].get(key))
                conflicts.append({'id': cid, 'conversation_number': numbers[cid],
                                  'kind': 'input', 'different_fields': changed,
                                  'resolution': 'Preserved existing Conversation input and judgment.'})
                continue
            if cid not in inputs:
                inputs[cid] = old_inputs[cid]
                added.append({'id': cid, 'conversation_number': numbers[cid]})
            if cid not in judged:
                judged[cid] = original
            elif judged[cid] != original:
                conflicts.append({'id': cid, 'conversation_number': numbers[cid], 'kind': 'judge',
                                  'resolution': 'Preserved existing Conversation judgment.'})
        merged_input = list(inputs.values())
        if added:
            self.stage(input_path, merged_input)
        merged_output = [judged[cid] for cid in inputs if cid in judged]
        if self.read(output_path) != merged_output:
            self.stage(output_path, merged_output)
        source_profiles = self.annotations(results / method, old_run)
        target_profiles = self.annotations(results / method, run)
        annotations, skipped = {}, []
        for name in ANNOTATORS:
            exported = dict(target_profiles[name])
            live_path = folder / 'annotations' / (name + '.json')
            live = self.read(live_path, {'schema': 1, 'run': run, 'annotator': name, 'annotations': {}})
            if live.get('run') != run or live.get('annotator') != name or not isinstance(live.get('annotations'), dict):
                raise ValueError('Invalid existing live annotation ownership: ' + str(live_path))
            export_added = live_added = 0
            for key, record in source_profiles[name].items():
                cid = record['id']
                if record['turn'] != 1 or cid not in first_wrong or not labelled(record):
                    continue
                if not first_turn_matches(first_wrong[cid]['input'], inputs[cid]):
                    skipped.append({'id': cid, 'conversation_number': numbers[cid], 'annotator': name,
                                    'turn': 1, 'reason': 'First-turn question, answer, context, gold, answerability or history differs.'})
                    continue
                copied = dict(record, conversation_number=numbers[cid])
                if 'run' in copied:
                    copied['run'] = run
                entry = {key: value for key, value in copied.items() if key in FIELDS}
                validate_changes({key: entry}, {key})
                if key not in exported:
                    exported[key] = copied
                    export_added += 1
                elif exported[key] != copied:
                    conflicts.append({'id': cid, 'annotator': name, 'kind': 'exported_annotation',
                                      'resolution': 'Preserved existing decision.'})
                if key not in live['annotations']:
                    live['annotations'][key] = entry
                    live_added += 1
                elif live['annotations'][key] != entry:
                    conflicts.append({'id': cid, 'annotator': name, 'kind': 'live_annotation',
                                      'resolution': 'Preserved existing decision.'})
            if export_added:
                self.stage(results / method / f'annotations_{run}_{name}.json', list(exported.values()))
            if live_added:
                live['updated_at'] = datetime.now(timezone.utc).isoformat()
                self.stage(live_path, live)
            annotations[name] = {'exported_added': export_added, 'live_added': live_added,
                                 'exported_total': len(exported)}
        for cid, row in judged.items():
            if row['input'] != input_fields(inputs[cid]):
                raise ValueError('Merged input/judgment mismatch: ' + cid)
        summary = {'run': run, 'source_run': old_run, 'original_conversations': len(original_input),
                   'added_conversations': len(added), 'total_conversations': len(inputs),
                   'total_turns': sum(len(turn_texts(row['conversation'])) for row in inputs.values()),
                   'judged_conversations': len(judged), 'first_turn_incorrect_in_convos': len(first_wrong),
                   'original_judge_source': self.relative(judge_source) if judge_source else None,
                   'added': added, 'annotations': annotations, 'conflicts': conflicts, 'skipped_annotations': skipped,
                   'missing_judgments': [{'id': cid, 'conversation_number': numbers[cid]}
                                         for cid in inputs if cid not in judged]}
        self.report['methods'][method] = summary
        changed = input_path.resolve() in self.writes or output_path.resolve() in self.writes or any(
            counts['exported_added'] or counts['live_added'] for counts in annotations.values())
        if changed:
            manifest = dict(summary, backup_directory=self.relative(self.backup),
                            source_input_sha256=sha(self.originals[input_path.resolve()]),
                            original_convos_input_sha256=sha(self.originals[(old_folder / 'input.json').resolve()]),
                            original_convos_output_sha256=sha(self.originals[(old_folder / 'out.mtrag.json').resolve()]),
                            number_registry_sha256=sha(self.originals[(self.root / 'annotate_server/conversation_numbers.json').resolve()]))
            self.stage(folder / 'imported_first_turn_failures.json', manifest)

    def apply(self):
        if not self.writes:
            return
        report_path = self.root / 'Annotate_result/Conversation_first_turn_import.json'
        self.report['source_hashes'] = {self.relative(path): sha(raw) for path, raw in self.originals.items()
                                       if raw is not None and path not in self.writes}
        self.report['changed_files'] = {self.relative(path): {'before': sha(self.originals[path]) if self.originals[path] else None,
                                                            'after': sha(raw)} for path, raw in self.writes.items()}
        self.stage(report_path, self.report)
        for path, original in self.originals.items():
            if (path.read_bytes() if path.exists() else None) != original:
                raise RuntimeError('File changed during preparation; nothing was imported: ' + str(path))
        # Save every replaced file before the first replacement.
        for path in self.writes:
            original = self.originals[path]
            if original is not None:
                backup = self.backup / self.relative(path)
                backup.parent.mkdir(parents=True, exist_ok=True)
                ResultStore._atomic(backup, original)
        for path, raw in self.writes.items():
            if (path.read_bytes() if path.exists() else None) != self.originals[path]:
                raise RuntimeError('Destination changed during import: ' + str(path))
            path.parent.mkdir(parents=True, exist_ok=True)
            ResultStore._atomic(path, raw)


def prepare(root=ROOT, methods=('HippoRag', 'Raptor')):
    plan = MergePlan(root)
    for method in methods:
        plan.prepare_method(method)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--methods', nargs='+', choices=tuple(CONVERSATION_RUNS), default=list(CONVERSATION_RUNS))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    plan = prepare(args.root, args.methods)
    print(json.dumps(plan.report, ensure_ascii=False, indent=2))
    if args.apply:
        plan.apply()
        print(f'Applied {len(plan.writes)} file writes. No model calls were made.')
    else:
        print('Dry run only. Pass --apply to write.')


if __name__ == '__main__':
    main()
