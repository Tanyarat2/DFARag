"""mt_v1 hide_rewritten_query: synthetic cases only."""
import json
import unittest
from pathlib import Path

from error_classification.ESEC.multi_turn import run as run_mt_v1
from error_classification.ESEC.multi_turn import retrieval as retrieval_mt
from error_classification.evidence_staged_method.evidence.question_hint import question_hint


def case():
    return {'case_id': 'X#2', 'original_question': 'name a few',
            'rewritten_question': 'Is following a guru a good idea?',
            'pipeline_metadata': {'target_turn': 2, 'rewritten_question_source': 'generation_trace.turn.rewritten_query'},
            '_classification_context': {'enabled': True, 'resolution': {'information_need': 'names'}}}


class HideRewrite(unittest.TestCase):
    def test_strip_removes_rewrite_and_source(self):
        c = case()
        s = run_mt_v1.strip_rewrite(c)
        self.assertNotIn('rewritten_question', s)
        self.assertNotIn('rewritten_question_source', s['pipeline_metadata'])
        self.assertNotIn('Is following a guru', json.dumps(s))
        self.assertIn('rewritten_question', c)            # input not mutated
        self.assertEqual(s['pipeline_metadata']['target_turn'], 2)

    def test_no_hint_and_no_query_packet_after_strip(self):
        s = run_mt_v1.strip_rewrite(case())
        self.assertIsNone(question_hint(s))
        saved = dict(retrieval_mt._CONFIG)
        try:
            retrieval_mt._CONFIG['retrieval_query_fields'] = ('generation_trace.turn.rewritten_query',)
            self.assertIsNotNone(retrieval_mt.query_check_packet(case()))
            self.assertIsNone(retrieval_mt.query_check_packet(s))
        finally:
            retrieval_mt._CONFIG.update(saved)

    def test_config_hides_rewrite(self):
        self.assertEqual(run_mt_v1.RETRIEVAL_QUERY_FIELDS, ())


if __name__ == '__main__':
    unittest.main()
