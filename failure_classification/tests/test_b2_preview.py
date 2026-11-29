"""B2 input projection and question-only preview use no gold labels or fake probes."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Question_generation.B2.inputs import load_cases
from Question_generation.B2 import preview


class B2PreviewTests(unittest.TestCase):
    def test_annotation_jsonl_uses_final_rag_answer_and_omits_gold_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.jsonl'
            path.write_text(json.dumps({'query_id': 7, 'question': 'Question?',
                'answer': 'SECRET GOLD', 'rag_answer_final': 'Original RAG answer',
                'error_category': 'SECRET LABEL', 'gold_documents': [{'text': 'SECRET DOCUMENT'}]}) + '\n')
            cases = load_cases(path)
        self.assertEqual(cases, [{'query_id': '7', 'question': 'Question?',
            'original_rag_answer': 'Original RAG answer', 'conversation_history': []}])

    def test_failure_data_preserves_identity_and_history_without_annotation_metadata(self):
        row = {'case_id': 'HippoRag:c#2', 'question': 'Question?', 'answer': 'RAG',
               'gold': 'SECRET', 'history': [{'role': 'user', 'content': 'Earlier?', 'notes': 'SECRET'}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.json'
            path.write_text(json.dumps([row]))
            cases = load_cases(path)
        self.assertEqual(cases[0]['query_id'], row['case_id'])
        self.assertEqual(cases[0]['original_rag_answer'], 'RAG')
        self.assertEqual(cases[0]['conversation_history'], [{'role': 'user', 'content': 'Earlier?'}])
        self.assertNotIn('SECRET', json.dumps(cases))

    def test_gold_answer_cannot_become_rag_answer_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.json'
            path.write_text(json.dumps([{'query_id': '7', 'question': 'Q?', 'answer': 'GOLD'}]))
            with self.assertRaisesRegex(ValueError, 'original_rag_answer'):
                load_cases(path)
            with self.assertRaisesRegex(ValueError, 'positive'):
                load_cases(path, 0)

    def test_preview_uses_production_review_but_never_invents_a_rag_response(self):
        cases = [{'query_id': 'case', 'question': 'When did the event occur?',
                  'original_rag_answer': 'It occurred in May.', 'conversation_history': []}]
        runner = SimpleNamespace(
            generate_text=lambda prompt: json.dumps({
                'claim_verification_questions': ['In which month, if any, did the event occur?'],
                'missing_information_questions': []}),
            review_question=lambda payload: {'accepted': True, 'stop': False,
                'reason': 'Checks the claimed event month.', 'factual_target': 'Event month'})
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            records = preview.preview_cases(cases, runner, directory)
            saved = json.loads((Path(directory) / 'preview_results.json').read_text())
        self.assertEqual(saved, records)
        self.assertEqual(records[0]['status'], 'question_proposed')
        self.assertTrue(records[0]['review_decisions'][0]['accepted'])
        self.assertNotIn('response', records[0])
        self.assertNotIn('turns', records[0])

    def test_dry_run_needs_no_key_and_makes_no_api_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'cases.json'
            path.write_text(json.dumps([{'query_id': '7', 'question': 'Q?', 'original_rag_answer': 'RAG'}]))
            argv = ['preview', '--input', str(path), '--output-dir', str(root / 'out'), '--dry-run']
            with patch('sys.argv', argv), patch.dict('os.environ', {}, clear=True), \
                    patch('openai.OpenAI') as client, contextlib.redirect_stdout(io.StringIO()):
                preview.main()
            client.assert_not_called()
            self.assertEqual(len(json.loads((root / 'out/inputs.json').read_text())), 1)
            self.assertFalse((root / 'out/preview_results.json').exists())

    def test_retry_preserves_successes_and_asks_only_failed_or_unprocessed_cases(self):
        cases = [{'query_id': key, 'question': 'Q?', 'original_rag_answer': 'RAG',
                  'conversation_history': []} for key in ('done', 'failed', 'unprocessed')]
        saved = [{**cases[0], 'status': 'question_proposed', 'first_question_only': True,
                  'questions': {'claim_verification_questions': ['Existing?'], 'missing_information_questions': []},
                  'review_decisions': []},
                 {**cases[1], 'status': 'error', 'error_type': 'AuthenticationError'}]
        generate = Mock(return_value=json.dumps({'claim_verification_questions': ['New question?'],
                                                'missing_information_questions': []}))
        runner = SimpleNamespace(generate_text=generate, review_question=lambda payload: {
            'accepted': True, 'stop': False, 'reason': 'Material target', 'factual_target': 'A fact'})
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            records = preview.preview_cases(cases, runner, directory, saved_records=saved)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(records[0], saved[0])
        self.assertEqual([r['status'] for r in records], ['question_proposed'] * 3)
        self.assertNotIn('error_type', records[1])

    def test_retry_cli_archives_failure_and_uses_openrouter_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'cases.json'
            path.write_text(json.dumps([{'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG'}]))
            argv = ['preview', '--input', str(path), '--output-dir', str(root / 'out')]
            runner = SimpleNamespace(model_settings={}, usage={},
                generate_text=Mock(side_effect=ConnectionError('offline fixture')),
                review_question=lambda payload: {'accepted': True, 'stop': False,
                    'reason': 'Material target', 'factual_target': 'A fact'})
            with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'router-test-fixture'}, clear=True), \
                    patch('openai.OpenAI') as client, \
                    patch.object(preview, 'DiagnosticModelRunner', return_value=runner), \
                    contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv', argv), self.assertRaises(ConnectionError):
                    preview.main()
                before = (root / 'out/preview_results.json').read_bytes()
                runner.generate_text = Mock(return_value=json.dumps({
                    'claim_verification_questions': ['Which fact?'], 'missing_information_questions': []}))
                with patch('sys.argv', argv + ['--retry-errors']):
                    preview.main()
            self.assertEqual(client.call_args.kwargs['base_url'], 'https://openrouter.ai/api/v1')
            backups = list((root / 'out/backups').glob('*/preview_results.json'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), before)
            self.assertEqual(json.loads((root / 'out/preview_results.json').read_text())[0]['status'], 'question_proposed')

    def test_retry_rejects_changed_configuration_before_reusing_results(self):
        case = {'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG', 'conversation_history': []}
        previous = {'question_model': 'old', 'review_model': 'reviewer', 'model_settings': {},
                    'planner_prompt_sha256': 'planner', 'reviewer_prompt_sha256': 'reviewer'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'summary.json').write_text(json.dumps(previous))
            (root / 'preview_results.json').write_text(json.dumps([{**case, 'status': 'error'}]))
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                preview.retry_records(root, [case], {**previous, 'question_model': 'new'})


if __name__ == '__main__':
    unittest.main()
