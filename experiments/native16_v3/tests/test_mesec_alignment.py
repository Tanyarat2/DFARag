"""MESEC must evaluate the saved interview target without changing main records."""
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import align_mesec_row
from error_classification.evidence_staged_method.data.multiturn import build_mtrag_case_input, validate_mtrag_case
from error_classification.ESEC.multi_turn import conditions


def fixture():
    history = [{'role': 'user', 'content': 'Earlier question'},
               {'role': 'assistant', 'content': 'Earlier answer'}]
    passage = {'id': 'p1', 'text': 'A fact from the original record.'}
    row = {'case_id': 'main:example', 'turn': 2, 'question': 'Current question',
           'answer': 'Original answer', 'history': history, 'generation_history': history,
           'conversation': history + [{'role': 'user', 'content': 'Current question'},
                                      {'role': 'assistant', 'content': 'Original answer'}],
           'contexts': [passage['text']], 'selected_passages': [passage],
           'retrieved_documents': [copy.deepcopy(passage)]}
    return row, build_mtrag_case_input(row), {'query_id': 'native:example'}


class MesecAlignmentTests(unittest.TestCase):
    def test_matching_main_execution_is_unchanged_except_explicit_alias(self):
        row, case, meta = fixture()
        before = copy.deepcopy(row)
        aligned = align_mesec_row(row, case, meta)
        self.assertEqual(row, before)
        self.assertEqual(aligned, dict(before, case_id=meta['query_id']))

    def test_unrecorded_target_answer_variant_is_rejected(self):
        row, case, meta = fixture()
        case['original_rag_answer'] = 'A different answer'
        with self.assertRaisesRegex(ValueError, 'explicit frozen answer variant'):
            align_mesec_row(row, case, meta)

    def test_recorded_variant_carries_its_own_answer_and_passages(self):
        row, case, meta = fixture()
        before = copy.deepcopy(row)
        case['original_rag_answer'] = 'Variant answer'
        passage = {'chunk_id': 'variant', 'text': 'Variant source.'}
        case['generation_context'] = [passage]
        case['retrieved_candidates'] = [copy.deepcopy(passage)]
        aligned = align_mesec_row(row, case, dict(meta, answer_variant='recorded_variant'))
        built = build_mtrag_case_input(aligned)
        validate_mtrag_case(built)
        self.assertEqual(built['original_rag_answer'], case['original_rag_answer'])
        self.assertEqual(built['generation_context'][0]['text'], passage['text'])
        self.assertEqual(aligned['conversation'][-1]['content'], case['original_rag_answer'])
        self.assertIn('b2_frozen_execution_alignment', aligned)
        self.assertEqual(row, before)

    def test_frozen_assistant_history_is_used_and_audited(self):
        row, case, meta = fixture()
        case['conversation_history'][1]['content'] = 'Saved earlier answer'
        aligned = align_mesec_row(row, case, meta)
        built = build_mtrag_case_input(aligned)
        validate_mtrag_case(built)
        self.assertEqual(built['conversation_history'], case['conversation_history'])
        self.assertIn('frozen_history_sha256', aligned['b2_frozen_execution_alignment'])
        self.assertEqual(row['history'][1]['content'], 'Earlier answer')

    def test_different_user_history_is_rejected(self):
        row, case, meta = fixture()
        case['conversation_history'][0]['content'] = 'Another user request'
        with self.assertRaisesRegex(ValueError, 'user history differs'):
            align_mesec_row(row, case, meta)

    def test_formatting_difference_preserves_exact_main_citable_source(self):
        row, case, meta = fixture()
        case['generation_context'][0]['text'] = 'A fact\nfrom the original record.'
        aligned = align_mesec_row(row, case, meta)
        self.assertEqual(aligned['selected_passages'][0]['text'], row['selected_passages'][0]['text'])

    def test_six_threads_keep_condition_packages_and_restore_nested_state(self):
        barrier = Barrier(6)
        def worker(i):
            source = f'worker_{i}'
            with conditions.scoped('B2', {source: {}}, source=source):
                barrier.wait(timeout=10)
                self.assertEqual(conditions.manifest()['evidence_source'], source)
                with conditions.scoped('B0'):
                    self.assertEqual(conditions.manifest()['condition'], 'B0')
                self.assertEqual(conditions.manifest()['evidence_source'], source)
            return conditions.manifest()['condition']
        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertEqual(list(pool.map(worker, range(6))), ['B0'] * 6)


if __name__ == '__main__':
    unittest.main()
