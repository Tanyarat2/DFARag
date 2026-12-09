"""finalize.py and the final rules in reranking.py / generation.py (synthetic data only)."""
import unittest

from error_classification.ESEC.multi_turn.finalize import e9_check, e12_check, e12_targets, e12_prompt, finalize
from error_classification.ESEC.multi_turn.generation import apply_e13_abstention, is_abstention
from error_classification.ESEC.multi_turn.reranking import e8_kept_gold

ROW = dict(case_id='X:1#1', question='Does it help?', answer='Yes, it helps a lot.', answerability='ANSWERABLE',
           gold_answers=['Yes, it improves focus and memory.'], history=[],
           selected_passages=[dict(id='p1', text='Exercise   improves focus\nand memory in children.')])


def pred(behaviors, labels):
    return dict(generator_input_assessment=dict(requirements=[dict(response_behavior=b) for b in behaviors]),
                final_detection=dict(failures=list(labels)))


def ranked(gold, retrieved, selected):
    return dict(gold_documents=[dict(document_id=g) for g in gold],
                retrieved_documents=[dict(document_id=d) for d in retrieved],
                selected_passages=[dict(document_id=d) for d in selected])


class E12CoverageTests(unittest.TestCase):
    def test_failure_with_exact_quote(self):
        raw = dict(decision='failure', passage_id='p1', passage_quote='improves focus and memory')
        self.assertEqual(e12_check(raw, ROW), ('failure', []))

    def test_bad_quote_or_passage_is_unknown(self):
        for pid, quote in [('p1', 'improves sleep quality a lot'), ('p9', 'improves focus and memory'), ('p1', 'focus')]:
            self.assertEqual(e12_check(dict(decision='failure', passage_id=pid, passage_quote=quote), ROW)[0], 'unknown')

    def test_no_failure_passes_through(self):
        self.assertEqual(e12_check(dict(decision='no_failure'), ROW), ('no_failure', []))

    def test_unanswerable_skipped(self):
        rows = {'a': dict(ROW, answerability='UNANSWERABLE'), 'b': ROW}
        self.assertEqual(e12_targets(rows, ['a', 'b']), ['b'])

    def test_prompt_has_reference_and_passage(self):
        p = e12_prompt(ROW)
        self.assertIn('Yes, it improves focus and memory.', p)
        self.assertIn('[p1]', p)


class E9PartialTests(unittest.TestCase):
    def test_failure_needs_answer_quote(self):
        self.assertEqual(e9_check(dict(decision='failure', answer_quote='it helps a lot'), ROW)[0], 'failure')
        self.assertEqual(e9_check(dict(decision='failure', answer_quote='not in the answer'), ROW)[0], 'unknown')


class E8KeptGoldTests(unittest.TestCase):
    def test_one_kept_must_be_first(self):
        self.assertEqual(e8_kept_gold(ranked(['g'], ['a', 'g'], ['a', 'b', 'g']))['status'], 'failure')
        self.assertEqual(e8_kept_gold(ranked(['g'], ['g'], ['g', 'a']))['status'], 'pass')

    def test_two_kept_need_more_than_half_in_top3(self):
        self.assertEqual(e8_kept_gold(ranked(['g', 'h'], ['g', 'h'], ['g', 'a', 'b', 'h']))['status'], 'failure')
        self.assertEqual(e8_kept_gold(ranked(['g', 'h'], ['g', 'h'], ['g', 'h', 'b']))['status'], 'pass')

    def test_none_kept_is_not_e8(self):
        self.assertEqual(e8_kept_gold(ranked(['g'], ['g'], ['a', 'b']))['status'], 'pass')


class E13AbstentionTests(unittest.TestCase):
    def test_abstention_e13_becomes_e12(self):
        p = pred(['abstained', 'unknown'], ['E4', 'E13'])
        self.assertTrue(apply_e13_abstention(p))
        self.assertEqual(p['final_detection']['failures'], ['E4', 'E12'])

    def test_answered_turn_keeps_e13(self):
        p = pred(['abstained', 'answered'], ['E13'])
        self.assertFalse(apply_e13_abstention(p))
        self.assertEqual(p['final_detection']['failures'], ['E13'])

    def test_no_abstained_requirement_is_not_abstention(self):
        self.assertFalse(is_abstention(pred(['unknown'], [])))


class FinalizeOrderTests(unittest.TestCase):
    def test_all_steps_in_order(self):
        row = dict(ROW, **ranked(['g'], ['a', 'g'], ['a', 'g']))
        preds = {'X:1#1': pred(['abstained'], ['E8', 'E13'])}
        records = {'e9_partial': {'X:1#1': dict(status='failure')}, 'e12_coverage': {'X:1#1': dict(status='failure')}}
        new, changed = finalize(preds, {'X:1#1': row}, records)
        self.assertEqual(new['X:1#1']['final_detection']['failures'], ['E8', 'E9', 'E12'])
        self.assertEqual(changed['E13->E12'], ['X:1#1'])
        self.assertTrue(new['X:1#1']['final_detection']['e12_coverage']['engine_e12_before'])
        self.assertEqual(preds['X:1#1']['final_detection']['failures'], ['E8', 'E13'])   # input not changed


if __name__ == '__main__':
    unittest.main()
