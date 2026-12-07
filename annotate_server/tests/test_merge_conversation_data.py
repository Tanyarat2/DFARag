"""Conversation imports preserve generated answers, original scores and human work."""
import json
from pathlib import Path
import tempfile
import unittest

from annotation_store import AnnotationStore
from tools.merge_conversation_data import prepare


IMPORTED = '251e29286cef45d899d7889e94ae25d5'
CONFLICT = '2cc753bcef23767c18aedad06c4405c4'
UNJUDGED = '34ac6bedd4b35167cc59e289893e206a'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def record(cid, answer):
    return {'id': cid, 'conversation': [
        {'role': 'user', 'content': 'Q1'}, {'role': 'assistant', 'content': answer},
        {'role': 'user', 'content': 'Q2'}, {'role': 'assistant', 'content': 'A2'}],
        'contexts': [['ctx1'], ['ctx2']], 'ground_truth_answers': ['gold1', 'gold2'],
        'answerability': ['ANSWERABLE', 'ANSWERABLE']}


def judgment(row, first='incorrect', threshold=.8):
    return {'id': row['id'], 'input': {k: v for k, v in row.items() if k != 'id'},
            'evaluation': {'turn_evaluations': [
                {'turn': 1, 'label': first, 'scores': {'conditioned_score': .4}},
                {'turn': 2, 'label': 'correct', 'scores': {'conditioned_score': .9}}]},
            'judge': {'thresholds': {'mtrag': threshold}, 'model': 'original-model'}}


class ConversationMergeTests(unittest.TestCase):
    def fixture(self, root):
        base = root / 'judge_run/runs/Conversation_HippoRag'
        old = root / 'judge_run/runs/convos_hipporag_q3_32b'
        source = [record(IMPORTED, 'Original A1'), record(CONFLICT, 'Old A1'), record(UNJUDGED, 'A1')]
        target = [record(CONFLICT, 'New A1'), record(UNJUDGED, 'A1')]
        write(root / 'annotate_server/conversation_numbers.json',
              {IMPORTED: 'C14', CONFLICT: 'C18', UNJUDGED: 'C23'})
        write(base / 'input.json', target)
        write(base / 'out.mtrag.recovery_fixture.json', [judgment(target[0], threshold=.7)])
        write(old / 'input.json', source)
        original_judgments = [judgment(source[0]), judgment(source[1]), judgment(source[2], 'correct')]
        write(old / 'out.mtrag.json', original_judgments)
        results = root / 'Annotate_result/HippoRag'
        for name in ('PS', 'KH', 'WN'):
            rows = [{'id': cid, 'turn': 1, 'annotator': name, 'failure_types': ['E9'],
                     'notes': 'Keep original note', 'evidence': []} for cid in (IMPORTED, CONFLICT, UNJUDGED)]
            rows.append({'id': IMPORTED, 'turn': 2, 'annotator': name, 'failure_types': ['E4']})
            write(results / f'annotations_convos_hipporag_q3_32b_{name}.json', rows)
        saved = {'id': CONFLICT, 'turn': 1, 'annotator': 'PS', 'failure_types': ['E12'],
                 'notes': 'New-answer review', 'custom_field': {'keep': True}}
        write(results / 'annotations_Conversation_HippoRag_PS.json', [saved])
        AnnotationStore(root / 'judge_run/runs').patch('Conversation_HippoRag', 'PS',
            {CONFLICT + '#1': {'failure_types': ['E12'], 'notes': 'New-answer review'}}, {CONFLICT + '#1'})
        return base, old, source, target, original_judgments, saved

    def test_backed_up_merge_keeps_conflicting_input_and_imports_only_matching_first_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, old, source, target, old_judgments, saved = self.fixture(root)
            source_bytes = {path: path.read_bytes() for path in old.glob('*.json')}
            source_bytes.update({path: path.read_bytes() for path in (root / 'Annotate_result/HippoRag').glob('annotations_convos_*.json')})
            before = {path: path.read_bytes() for path in [base / 'input.json',
                base / 'annotations/PS.json', root / 'Annotate_result/HippoRag/annotations_Conversation_HippoRag_PS.json']}
            plan = prepare(root, ('HippoRag',))
            summary = plan.report['methods']['HippoRag']
            self.assertEqual(summary['added_conversations'], 1)
            self.assertEqual(summary['total_conversations'], 3)
            self.assertEqual(summary['total_turns'], 6)
            self.assertEqual(len(summary['conflicts']), 1)
            self.assertEqual(len(summary['skipped_annotations']), 3)
            self.assertTrue(all(row['exported_added'] == row['live_added'] == 1 for row in summary['annotations'].values()))
            plan.apply()
            merged = json.loads((base / 'input.json').read_text())
            self.assertEqual(merged[:2], target)
            self.assertEqual(merged[-1], source[0])
            output = {row['id']: row for row in json.loads((base / 'out.mtrag.json').read_text())}
            self.assertEqual(output[IMPORTED], old_judgments[0])
            self.assertEqual(output[CONFLICT]['input']['conversation'][1]['content'], 'New A1')
            self.assertNotIn(UNJUDGED, output)
            for name in ('PS', 'KH', 'WN'):
                exported = json.loads((root / f'Annotate_result/HippoRag/annotations_Conversation_HippoRag_{name}.json').read_text())
                copied = next(row for row in exported if row['id'] == IMPORTED)
                self.assertEqual(copied['turn'], 1)
                self.assertEqual(copied['conversation_number'], 'C14')
                self.assertEqual(copied['notes'], 'Keep original note')
                self.assertTrue(all(row['turn'] == 1 for row in exported))
                live = AnnotationStore(root / 'judge_run/runs').read('Conversation_HippoRag', name)
                self.assertIn(IMPORTED + '#1', live['annotations'])
                self.assertNotIn(IMPORTED + '#2', live['annotations'])
            self.assertEqual(json.loads((root / 'Annotate_result/HippoRag/annotations_Conversation_HippoRag_PS.json').read_text())[0], saved)
            self.assertTrue(all(path.read_bytes() == raw for path, raw in source_bytes.items()))
            self.assertTrue(all((plan.backup / path.relative_to(root)).read_bytes() == raw for path, raw in before.items()))
            self.assertEqual(prepare(root, ('HippoRag',)).writes, {})

    def test_concurrent_change_aborts_before_any_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, *_ = self.fixture(root)
            original = (base / 'input.json').read_bytes()
            plan = prepare(root, ('HippoRag',))
            path = root / 'Annotate_result/HippoRag/annotations_Conversation_HippoRag_KH.json'
            path.write_text('[]')
            with self.assertRaisesRegex(RuntimeError, 'File changed'):
                plan.apply()
            self.assertEqual((base / 'input.json').read_bytes(), original)
            self.assertFalse((base / 'out.mtrag.json').exists())


if __name__ == '__main__':
    unittest.main()
