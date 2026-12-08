"""mt_v1 E8 professor rule: synthetic only."""
import unittest
from unittest.mock import patch

from error_classification.ESEC.multi_turn import reranking as e8_prof


def frozen(n, top, e8=False):
    return lambda case: {'retrieved_gold_document_ids': [f'd{i}' for i in range(n)],
                         'top_k_gold_document_ids': [f'd{i}' for i in range(top)], 'e8_failure': e8}


class ProfE8(unittest.TestCase):
    def test_rule_table(self):
        cases = {(0, 0): False, (1, 1): False, (1, 0): True, (2, 2): False, (2, 1): True, (3, 2): False,
                 (3, 1): True, (4, 2): True, (4, 3): False, (5, 3): False, (5, 2): True}
        for (n, top), want in cases.items():
            self.assertEqual(e8_prof.prof_e8(n, top), want, (n, top))

    def test_differs_from_frozen_only_from_four(self):
        frozen_rule = lambda n, top: top < min(2, n)
        for n in range(1, 4):
            for top in range(n + 1):
                self.assertEqual(e8_prof.prof_e8(n, top), frozen_rule(n, top))
        self.assertTrue(e8_prof.prof_e8(4, 2)) ; self.assertFalse(frozen_rule(4, 2))

    def test_wrapper_overrides_and_keeps_unknown(self):
        with patch.dict(e8_prof._FROZEN, {'reranking_document_metrics': frozen(4, 2, False)}):
            m = e8_prof.reranking_document_metrics({})
            self.assertTrue(m['e8_failure']); self.assertFalse(m['frozen_e8_failure'])
            self.assertEqual(m['required_top_k_gold_documents'], 3); self.assertEqual(m['rule'], e8_prof.POLICY)
        with patch.dict(e8_prof._FROZEN, {'reranking_document_metrics': frozen(4, 0, None)}):
            self.assertIsNone(e8_prof.reranking_document_metrics({})['e8_failure'])

    def test_no_e8_when_e7_explains_it(self):
        def metrics(retrieved, top, lost):
            return lambda case: {'retrieved_gold_document_ids': retrieved, 'top_k_gold_document_ids': top,
                                 'lost_gold_document_ids': lost, 'e7_failure': bool(lost) and len(lost) / len(retrieved) >= .5,
                                 'e8_failure': False}
        # 2 retrieved, 1 dropped by reranking -> E7 explains the missing top-3 document: no E8
        with patch.dict(e8_prof._FROZEN, {'reranking_document_metrics': metrics(['a', 'b'], ['a'], ['b'])}):
            m = e8_prof.reranking_document_metrics({})
            self.assertTrue(m['e8_count_rule']); self.assertTrue(m['e8_suppressed_by_e7']); self.assertFalse(m['e8_failure'])
        # 2 retrieved, both forwarded, one at rank 4-5 -> E8 (no E7)
        with patch.dict(e8_prof._FROZEN, {'reranking_document_metrics': metrics(['a', 'b'], ['a'], [])}):
            m = e8_prof.reranking_document_metrics({})
            self.assertTrue(m['e8_failure']); self.assertFalse(m['e8_suppressed_by_e7'])
        # 4 retrieved: 2 dropped (E7) and 1 forwarded below top 3 -> E8 stays
        with patch.dict(e8_prof._FROZEN, {'reranking_document_metrics': metrics(['a', 'b', 'c', 'd'], ['a'], ['b', 'c'])}):
            m = e8_prof.reranking_document_metrics({})
            self.assertTrue(m['e8_failure'])


if __name__ == '__main__':
    unittest.main()
