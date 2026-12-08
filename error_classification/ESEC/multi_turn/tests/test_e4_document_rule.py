"""MESEC E4 document rule (synthetic cases only)."""
import unittest
from error_classification.ESEC.multi_turn import retrieval


def case(gold, retrieved):
    return {'gold_source_documents': [{'doc_id': d} for d in gold],
            'retrieved_candidates': [{'doc_id': d, 'chunk_id': f'{d}_0'} for d in retrieved],
            'trace_status': {'retrieved_candidates': 'complete'}}


class E4DocumentRule(unittest.TestCase):
    def test_threshold(self):
        for gold, ret, want in [(['a', 'b', 'c', 'd'], ['a'], 'failure'),        # 25%
                                (['a', 'b'], ['a'], 'pass'),                       # exactly 50% -> no E4
                                (['a', 'b', 'c'], ['a', 'x'], 'failure'),          # 33%
                                (['a', 'b', 'c'], ['a', 'b'], 'pass'),             # 67%
                                (['a'], ['x'], 'failure'),                         # 0%
                                ([], ['x'], 'pass')]:                              # no gold -> no E4
            self.assertEqual(retrieval.e4_document_rule(case(gold, ret))['status'], want, (gold, ret))

    def test_semantic_e4_replaced(self):
        retrieval._FROZEN_E4.setdefault('add_stage_selection', lambda r: r)
        try:
            r = {'label_assessments': {'E4': {'status': 'supported'}}, 'supported_failures': ['E4', 'E13']}
            out = retrieval.add_stage_selection(r)
            self.assertEqual(out['label_assessments']['E4']['status'], 'replaced_by_document_rule')
            self.assertEqual(out['supported_failures'], ['E13'])
        finally:
            if retrieval._FROZEN_E4.get('add_stage_selection').__name__ == '<lambda>':
                retrieval._FROZEN_E4.clear()


if __name__ == '__main__':
    unittest.main()
