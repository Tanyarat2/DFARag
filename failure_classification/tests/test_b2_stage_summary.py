"""Compact stage grouping must preserve labels and provenance distinctions."""
import copy
from html.parser import HTMLParser
import unittest

from Question_generation.B2.stage_summary import stage_rows, render_stage_summary
from .test_b2_stage_evidence import prepared_stage


def case():
    return {'status': 'complete', 'evidence_case': prepared_stage(), 'turns': [],
            'final_attribution': {'attribution_status': 'partially_established', 'primary_failure': None,
                'supported_failures': ['E9', 'E10'],
                'label_names': {'E9': 'Abstention Failure', 'E10': 'Fabricated Content'},
                'answer_defect': {'summary': 'The original answer asserts unsupported guidance.'}}}


class Depth(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.rows = []
        self.long_explanations = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'details':
            self.depth += 1
            assert 'open' not in attrs
        if 'data-stage' in attrs:
            self.rows.append((attrs['data-stage'], self.depth))
    def handle_endtag(self, tag):
        if tag == 'details':
            self.depth -= 1
    def handle_data(self, data):
        if data in ('Why this attribution?', 'Which stages can we inspect?', 'Saved experiment: retrieval & selection'):
            self.long_explanations.append((data, self.depth))


class StageSummaryTests(unittest.TestCase):
    def test_generation_labels_group_correctly_and_provisional_reranking_signals_do_not_become_labels(self):
        rows = stage_rows(case())
        self.assertEqual([r['stage'] for r in rows], ['Chunking', 'Retrieval', 'Reranking', 'Generation'])
        self.assertEqual([r['range'] for r in rows], ['E1–E3', 'E4–E6', 'E7–E8', 'E9–E16'])
        self.assertEqual(rows[3]['labels'], ['E9', 'E10'])
        self.assertEqual(rows[2]['labels'], [])
        self.assertEqual(rows[2]['status'], 'Insufficient evidence')
        self.assertIn('3/3', rows[1]['experiment_note'])
        self.assertIn('E7, E8: provisional', rows[2]['experiment_note'])
        self.assertEqual(rows[0]['status'], 'Insufficient evidence')

    def test_all_sixteen_codes_have_exactly_one_requested_stage(self):
        record = case()
        record['final_attribution']['supported_failures'] = [f'E{i}' for i in range(1, 17)]
        rows = stage_rows(record)
        self.assertEqual([r['labels'] for r in rows], [[f'E{i}' for i in range(a, b + 1)]
                                                     for a, b in [(1, 3), (4, 6), (7, 8), (9, 16)]])
        self.assertTrue(all(r['status'] == 'Supported' for r in rows))

    def test_long_reasoning_is_collapsed_and_four_stage_rows_are_visible(self):
        parser = Depth()
        parser.feed(render_stage_summary(case(), 'result-1'))
        self.assertEqual(parser.rows, [(n, 0) for n in ['Chunking', 'Retrieval', 'Reranking', 'Generation']])
        self.assertGreater(len(parser.long_explanations), 1)
        self.assertTrue(all(depth > 0 for _, depth in parser.long_explanations))
        self.assertEqual(parser.depth, 0)

    def test_rendering_does_not_modify_saved_results_and_escapes_content(self):
        record = case()
        record['final_attribution']['answer_defect']['summary'] = '<script>unsafe</script>'
        before = copy.deepcopy(record)
        page = render_stage_summary(record, 'result-1')
        self.assertEqual(record, before)
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertIn('Later-experiment notes are provisional', page)

    def test_missing_references_or_unrun_attribution_do_not_produce_false_negative_results(self):
        record = case()
        record.pop('final_attribution')
        record['status'] = 'prepared'
        record['evidence_case']['stage_audit']['saved_experiment']['metrics']['reference_ids'] = []
        rows = stage_rows(record)
        self.assertEqual(rows[3]['status'], 'Not run')
        self.assertIn('has not run', rows[3]['reason'])
        self.assertIn('undefined', rows[1]['experiment_note'])
        self.assertIn('undefined', rows[2]['experiment_note'])


if __name__ == '__main__':
    unittest.main()
