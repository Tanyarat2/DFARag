"""Fresh corpus reruns must be discoverable and report their actual coverage."""
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2.interview_server import discover_runs, run_metrics


class CorpusPublicationTests(unittest.TestCase):
    def test_saved_native_runs_are_discoverable_without_including_other_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('native16_live_pilot_6', 'native16_corpus_rerun_20261211_2305', 'b2_followup_example', 'unrelated'):
                folder = root / name
                folder.mkdir()
                (folder / 'inputs.json').write_text('[]')
                (folder / 'selection.json').write_text('{"selection": []}')
            self.assertEqual(set(discover_runs(root)), {
                'native16_live_pilot_6', 'native16_corpus_rerun_20261211_2305', 'b2_followup_example'})

    def test_partial_scores_are_explicitly_limited_to_completed_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            report = {'aligned_available_pairs': {
                'b0': {'precision': .32, 'recall': .19, 'f1': .2388},
                'b2': {'precision': .5, 'recall': .4, 'f1': .4444}},
                'primary_aligned_available': 11, 'available_pairs': 12,
                'total_selected': 16, 'status': 'partial',
                'per_label_aligned': {'E4': {'support': 4,
                    'b0': {'f1': 0.0}, 'b2': {'precision': .5, 'recall': .75, 'f1': .6}}}}
            (folder / 'gold_metrics.json').write_text(json.dumps(report))
            html = run_metrics(folder)
            self.assertIn('12/16 turns classified', html)
            self.assertIn('11 aligned turns', html)
            self.assertIn('Partial results', html)
            self.assertIn('44.44%', html)
            self.assertIn('E4 / E7 / E8 scores', html)
            self.assertIn('60.00%', html)

    def test_older_published_metrics_are_still_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            score = {'cases': 15, 'micro_precision': .32, 'micro_recall': .19, 'micro_f1': .2388}
            (folder / 'gold_metrics.json').write_text(json.dumps({'results': {'aligned_15': {'b0': score, 'b2': score}}}))
            html = run_metrics(folder)
            self.assertIn('15 aligned turns', html)
            self.assertIn('23.88%', html)
            self.assertNotIn('Partial results', html)


if __name__ == '__main__':
    unittest.main()
