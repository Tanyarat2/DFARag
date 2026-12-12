import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from Question_generation.B2.evaluate_saved_context import _gold_for_entry
from Question_generation.B2.pilot_turns import load_pilot
from Question_generation.B2.source_rag import source_answerer


class SourcePilotTests(unittest.TestCase):
    def test_new_sample_matches_reviews(self):
        cases, selection = load_pilot('Failure_data/RAG_N', version='v3')
        self.assertEqual(len(cases), 10)
        self.assertEqual({s['domain'] for s in selection}, {'govt', 'cloud', 'fiqa', 'clapnq'})
        codes = set()
        for entry in selection:
            labels = _gold_for_entry(Path('Annotate_result'), entry)
            self.assertTrue(labels, entry['query_id'])
            codes.update(labels)
        self.assertEqual(codes, {'E4','E5','E6','E7','E8','E9','E10','E12','E13','E14','E15'})
        for run in ('Vector_N', 'Raptor_N', 'SelfRAG_N', 'HippoRag_N'):
            turns = [s['original_turn'] for s in selection if s['source_run'] == run]
            self.assertEqual(min(turns), 1)
            self.assertGreater(max(turns), 1)

    def test_followup_runs_on_matching_backend(self):
        source = {'source_run': 'SelfRAG_N', 'domain': 'cloud'}
        case = {'query_id': 'case', 'question': 'original?', 'original_rag_answer': 'old',
                'conversation_history': [], 'generation_context': [], 'pilot_trace': {}}
        adapter = Mock(side_effect=lambda **kw: {'source_run': 'SelfRAG_N', 'fresh_retrieval': kw['mode'] == 'fresh',
                       'abstained': True, 'retrieved_candidates': [], 'generation_context': [],
                       'pipeline_metadata': {'generator_model': 'original', 'generator_revision': 'v1',
                                             'index_revision': 'v1', 'generation_config': {'temperature': 0}},
                       'answer': 'unknown'})
        verify = Mock(return_value={'claims': [{'claim': 'unknown', 'status': 'insufficient_evidence',
                        'evidence': [], 'explanation': 'No evidence'}], 'unresolved': ['target']})
        gate = Mock(return_value={'action': 'fresh_retrieval', 'reason': 'Test recoverability'})
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'record.json'
            checkpoint.write_text(json.dumps([{'query_id': 'case', 'turns': [
                {'question': 'first?', 'response': 'first'}]}]))
            ask = source_answerer(adapter, source, case, checkpoint,
                                  verify_answer=verify, decide_retrieval=gate)
            self.assertTrue(ask('second?')['fresh_retrieval'])
            self.assertEqual([c.kwargs['mode'] for c in adapter.call_args_list], ['frozen', 'fresh'])
            self.assertEqual(adapter.call_args_list[0].kwargs['previous_turns'],
                             adapter.call_args_list[1].kwargs['previous_turns'])
            ask('second?')
            self.assertEqual(adapter.call_count, 2)
            self.assertEqual(adapter.call_args.kwargs['previous_turns'],
                             [{'question': 'first?', 'answer': 'first'}])
            adapter.side_effect = lambda **kw: {'source_run': 'Vector_N'}
            with self.assertRaises(ValueError):
                ask('different?')

    def test_trace_decision_keeps_frozen_answer(self):
        source = {'source_run': 'Vector_N', 'domain': 'cloud'}
        case = {'query_id': 'v', 'question': 'q', 'original_rag_answer': 'a',
                'conversation_history': [], 'generation_context': [], 'pilot_trace': {}}
        adapter = Mock(return_value={
            'source_run': 'Vector_N', 'answer': 'unknown', 'abstained': True,
            'fresh_retrieval': False, 'retrieved_candidates': [], 'generation_context': [],
            'pipeline_metadata': {'generator_model': 'original', 'generator_revision': 'v1',
                                  'index_revision': 'v1', 'generation_config': {'temperature': 0}}})
        verification = {'claims': [{'claim': 'unknown', 'status': 'insufficient_evidence',
                         'evidence': [], 'explanation': 'Missing'}], 'unresolved': ['target']}
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'record.json'
            checkpoint.write_text(json.dumps([{'query_id': 'v', 'turns': []}]))
            for action in ('stop', 'inspect_original_trace'):
                ask = source_answerer(adapter, source, case, checkpoint,
                    verify_answer=lambda payload: verification,
                    decide_retrieval=lambda payload: {'action': action, 'reason': 'Original trace settles it'})
                self.assertFalse(ask(action)['fresh_retrieval'])
            self.assertEqual(adapter.call_count, 2)

    def test_missing_baseline_uses_only_complete_pairs(self):
        from unittest.mock import patch
        from Question_generation.B2.evaluate_saved_context import evaluate
        def row(key, predicted):
            return {'case_id': key, 'engine': 'mesec', 'model': 'stub', 'gold': ['E12'],
                    'predicted': predicted, 'exact_match': predicted == ['E12'],
                    'provenance_status': 'legacy_unverified'}
        def result(rows):
            return {'summary': {'micro_f1': 0, 'macro_f1_present_labels': 0},
                    'cases': rows, 'per_label': {}, 'coverage': {'available': len(rows)}}
        with patch('Question_generation.B2.evaluate_saved_context._evaluate_result_file',
                   side_effect=[result([row('a', ['E12']), row('b', [])]),
                                result([row('a', [])])]):
            comparison = evaluate(Path('.'), Path('.'))['b0_comparison']
        self.assertEqual(comparison['paired_cases'], 1)
        self.assertEqual(comparison['b2_summary']['micro_f1'], 1)
        self.assertEqual(comparison['delta_micro_f1'], 1)
