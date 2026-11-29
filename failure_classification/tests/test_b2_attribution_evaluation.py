"""Positive-label metrics cannot be inflated by true negatives, unknowns or other runs."""
import copy
import unittest

from Question_generation.B2.evaluate_attribution import evaluate, ANNOTATORS


def example(labels=('E4', 'E5', 'E10'), predicted=('E5', 'E10')):
    key = ('raptor', 'c', 1)
    profiles = {a: {key: {'eligible': True, 'labels': list(labels)}} for a in ANNOTATORS}
    record = {'query_id': 'Raptor:c#1', 'source_method': 'Raptor', 'conversation_id': 'c', 'original_turn': 1,
              'status': 'complete', 'final_attribution': {'supported_failures': list(predicted)},
              'failure_type_coverage': {'E4': {'result': 'unknown'}}}
    return record, profiles


class EvaluationTests(unittest.TestCase):
    def test_exactly_half_is_not_more_than_half_and_unknown_positive_is_a_miss(self):
        record, profiles = example()
        retrieval = evaluate([record], profiles)['stages']['Retrieval']
        self.assertEqual(retrieval['recall'], .5)
        self.assertFalse(retrieval['more_than_half_recovered'])
        self.assertEqual(retrieval['fn'], 1)
        self.assertEqual(retrieval['precision'], 1)
        self.assertIsNone(evaluate([record], profiles)['stages']['Reranking']['recall'])

    def test_predicting_every_code_does_not_meet_a_precision_and_recall_target(self):
        record, profiles = example(labels=('E10',), predicted=tuple(f'E{i}' for i in range(9, 17)))
        generation = evaluate([record], profiles)['stages']['Generation']
        self.assertEqual(generation['recall'], 1)
        self.assertEqual(generation['precision'], 1 / 8)
        self.assertFalse(generation['precision_and_recall_above_half'])

    def test_other_execution_predictions_are_excluded_from_same_execution_scores(self):
        record, profiles = example(labels=('E7',), predicted=('E7',))
        record['final_attribution']['label_scopes'] = {'E7': 'saved-experiment:later'}
        strict = evaluate([record], profiles)
        proxy = evaluate([record], profiles, scope='saved-record-proxy')
        self.assertEqual(strict['stages']['Reranking']['recall'], 0)
        self.assertEqual(proxy['stages']['Reranking']['recall'], 1)
        self.assertIn('NOT same-execution accuracy', proxy['interpretation'])

    def test_majority_is_not_union_and_missing_annotators_are_not_silently_accepted(self):
        record, profiles = example(labels=(), predicted=('E4',))
        profiles['KH'][('raptor', 'c', 1)]['labels'] = ['E4']
        self.assertEqual(evaluate([record], profiles)['stages']['Retrieval']['fp'], 1)
        profiles['WN'].clear()
        self.assertEqual(evaluate([record], profiles)['matched_turns'], 0)


if __name__ == '__main__':
    unittest.main()
