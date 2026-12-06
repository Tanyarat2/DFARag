"""Original decisions must never be attached to a regenerated answer by ID alone."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from annotation_store import AnnotationStore
from tools import import_first_turn_annotations as migration
import make_result_review as review
from agreement_results import build_results


class FirstTurnImportTests(unittest.TestCase):
    def test_c_and_convos_exports_remain_separate_for_both_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy, current = review.LEGACY_RUNS['HippoRag'], review.RUNS['HippoRag']
            for run, code in [(legacy, 'E4'), (current, 'E9')]:
                (root / f'annotations_{run}_PS.json').write_text(json.dumps([
                    {'id': 'case', 'turn': 1, 'annotator': 'PS', 'failure_types': [code]}]))
            for run, expected in [(legacy, 'E4'), (current, 'E9')]:
                profiles, warnings = review.read_annotations(root, run)
                self.assertEqual(warnings, [])
                self.assertEqual(profiles['PS']['case#1']['failure_types'], [expected])

    def test_import_checks_evidence_preserves_decisions_and_seeds_both_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results, runs = root / 'results', root / 'runs'
            method = 'HippoRag'
            legacy, current = review.LEGACY_RUNS[method], review.RUNS[method]
            source_dir, target_dir = runs / legacy, runs / current
            source_dir.mkdir(parents=True); target_dir.mkdir()
            (results / method).mkdir(parents=True)
            cid = '251e29286cef45d899d7889e94ae25d5'
            mismatch = '34ac6bedd4b35167cc59e289893e206a'
            source = {'conversation': [{'role': 'user', 'content': 'Question'},
                                       {'role': 'assistant', 'content': 'Original answer'}],
                      'contexts': [['Original passage']], 'ground_truth_answers': ['Gold'],
                      'answerability': ['ANSWERABLE']}
            target = dict(copy.deepcopy(source), id=cid)
            changed = dict(copy.deepcopy(source), id=mismatch)
            changed['contexts'] = [['A different passage']]
            (target_dir / 'input.json').write_text(json.dumps([target, changed]))
            judged = [{'id': key, 'input': source, 'evaluation': {'turn_evaluations': [
                {'turn': 1, 'label': 'incorrect'}]}} for key in (cid, mismatch)]
            (source_dir / 'out.mtrag.json').write_text(json.dumps(judged))
            for annotator in migration.ANNOTATORS:
                records = [{'id': key, 'turn': 1, 'annotator': annotator,
                            'failure_types': ['E9'], 'notes': 'Original evidence note'}
                           for key in (cid, mismatch)]
                records.extend([{'id': cid, 'turn': 2, 'annotator': annotator, 'failure_types': ['E4']}])
                (results / method / f'annotations_{legacy}_{annotator}.json').write_text(json.dumps(records))
            current_path = results / method / f'annotations_{current}_PS.json'
            current_path.write_text(json.dumps([{'id': cid, 'turn': 1, 'annotator': 'PS',
                                                'failure_types': ['E12']}]))
            live = AnnotationStore(runs)
            live.patch(current, 'PS', {cid + '#1': {'failure_types': ['E12']}}, {cid + '#1'})
            before = {path: path.read_bytes() for path in (results / method).glob(f'*{legacy}*.json')}
            with mock.patch.dict(review.RUNS, {method: current}, clear=True):
                writes, report = migration.plan_import(results, runs)
                self.assertEqual(report['summary'][method]['PS']['exports_added'], 0)
                self.assertEqual(report['summary'][method]['KH']['exports_added'], 1)
                self.assertEqual(len(report['skipped']), 3)
                self.assertEqual(len(report['preserved_conflicts']), 2)
                concurrent = results / method / f'annotations_{current}_KH.json'
                concurrent.write_text('[]')
                with self.assertRaisesRegex(RuntimeError, 'C annotation changed'):
                    migration.apply_import(writes, report, results)
                concurrent.unlink()
                migration.apply_import(writes, report, results)
                exported, warnings = review.read_annotations(results / method, current)
                self.assertEqual(warnings, [])
                self.assertEqual(list(exported['KH']), [cid + '#1'])
                self.assertEqual(exported['KH'][cid + '#1']['conversation_number'], 'C14')
                self.assertEqual(exported['KH'][cid + '#1']['notes'], 'Original evidence note')
                self.assertEqual(exported['PS'][cid + '#1']['failure_types'], ['E12'])
                for source_name in ('exports', 'live'):
                    data = build_results(results, runs, source_name, dataset='C_')
                    self.assertEqual(data['methods'][method]['total'], 1)
                    self.assertEqual(data['methods'][method]['run'], current)
                    self.assertEqual(data['methods'][method]['rows'][0]['conversation_number'], 'C14')
                repeat, _ = migration.plan_import(results, runs)
                self.assertEqual(repeat, [])
            self.assertTrue(all(path.read_bytes() == raw for path, raw in before.items()))

    def test_same_id_and_answer_with_different_gold_is_not_a_match(self):
        source = {'conversation': [{'role': 'user', 'content': 'Q'},
                                   {'role': 'assistant', 'content': 'A'}],
                  'contexts': [['Context']], 'ground_truth_answers': ['Gold']}
        target = dict(source, ground_truth_answers=['Revised gold'])
        self.assertFalse(migration.first_turn_matches(source, target))
        self.assertFalse(migration.first_turn_matches({'conversation': []}, {'conversation': []}))


if __name__ == '__main__':
    unittest.main()
