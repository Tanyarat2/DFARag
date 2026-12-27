"""Shared benchmark numbers stay stable across runs, subsets, and exports."""
import json
from pathlib import Path
import tempfile
import unittest

from annotation_store import AnnotationStore
from conversation_numbers import numbers_for, registry
from make_annotation import build_data
from annotation_server import initial_data
from make_result_review import read_annotations


class ConversationNumberTests(unittest.TestCase):
    def test_registered_numbers_cover_current_vector_and_are_shared_by_subsets(self):
        root = Path(__file__).resolve().parents[2]
        mapping = registry()
        vector = json.loads((root / 'judge_run/runs/Vector_N/input.json').read_text(encoding='utf-8'))
        self.assertEqual(set(mapping), {row['id'] for row in vector})
        self.assertEqual(set(mapping.values()), {f'C{i:02d}' for i in range(1, len(vector) + 1)})
        for method in ('HippoRag_N', 'Raptor_N', 'Vector_N'):
            inputs = json.loads((root / f'judge_run/runs/{method}/input.json').read_text(encoding='utf-8'))
            ids = [row['id'] for row in inputs]
            self.assertEqual(numbers_for(reversed(ids)), {cid: mapping[cid] for cid in ids})

    def test_generated_and_lazy_rows_use_shared_numbers(self):
        ids = list(registry())[3:5]
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 'input.json').write_text(json.dumps([
                {'id': cid, 'conversation': [{'role': 'user', 'content': 'Question'},
                                             {'role': 'assistant', 'content': 'Answer'}]}
                for cid in reversed(ids)]), encoding='utf-8')
            data = build_data(work, live=True)
            for row in initial_data(data)['rows']:
                self.assertEqual(row['conversation_number'], registry()[row['id']])
            self.assertEqual(data['rows'][0]['conversation_number'], 'C05')

    def test_unrelated_dataset_keeps_local_numbers(self):
        self.assertEqual(numbers_for(['case', 'other', 'case']), {'case': 'C01', 'other': 'C02'})

    def test_autosave_uses_server_number_instead_of_imported_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'pilot').mkdir()
            store = AnnotationStore(folder)
            store.patch('pilot', 'PS', {'case#1': {'notes': 'Preserved', 'conversation_number': 'C99'}},
                        {'case#1'}, {'case#1': 'C04'})
            entry = store.read('pilot', 'PS')['annotations']['case#1']
            self.assertEqual(entry['conversation_number'], 'C04')
            self.assertEqual(entry['notes'], 'Preserved')

    def test_existing_exports_match_registered_numbers_when_present(self):
        root = Path(__file__).resolve().parents[2] / 'Annotate_result'
        mapping = registry()
        for folder in root.iterdir():
            if not folder.is_dir() or folder.name.startswith('.'):
                continue
            profiles, _ = read_annotations(folder, folder.name)
            ids = {key.rsplit('#', 1)[0] for rows in profiles.values() for key in rows}
            displayed = numbers_for(ids)
            for cid in ids & mapping.keys():
                self.assertEqual(displayed[cid], mapping[cid], str(folder))


if __name__ == '__main__':
    unittest.main()
