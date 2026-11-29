"""Budget model settings reach requests and are respected during checkpoint reuse."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Question_generation.B2 import preview
from Question_generation.B2.dynamic_followup_q import DiagnosticModelRunner, run_dynamic_method
from Question_generation.B2.model_defaults import DEFAULT_MODEL, reasoning_effort_for


class B2ModelDefaultsTests(unittest.TestCase):
    def client(self):
        response = SimpleNamespace(model=DEFAULT_MODEL, usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=SimpleNamespace(content='{}'))])
        create = Mock(return_value=response)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create

    def test_luna_uses_low_reasoning_and_other_models_keep_provider_defaults(self):
        self.assertEqual(reasoning_effort_for(DEFAULT_MODEL), 'low')
        self.assertEqual(reasoning_effort_for('gpt-6-luna'), 'low')
        self.assertEqual(reasoning_effort_for(DEFAULT_MODEL, 'none'), 'none')
        self.assertIsNone(reasoning_effort_for('other/model'))

    def test_request_keeps_json_mode_and_token_cap_with_low_reasoning(self):
        client, create = self.client()
        runner = DiagnosticModelRunner(client, DEFAULT_MODEL, DEFAULT_MODEL)
        runner.generate_text('Return JSON')
        request = create.call_args.kwargs
        self.assertEqual(request['model'], DEFAULT_MODEL)
        self.assertEqual(request['reasoning_effort'], 'low')
        self.assertEqual(request['response_format'], {'type': 'json_object'})
        self.assertEqual(request['max_completion_tokens'], 2000)
        self.assertEqual(runner.model_settings['question_review']['reasoning_effort'], 'low')

    def test_explicit_no_reasoning_override_reaches_request(self):
        client, create = self.client()
        runner = DiagnosticModelRunner(client, DEFAULT_MODEL, DEFAULT_MODEL, reasoning_effort='none')
        runner.generate_text('Return JSON')
        self.assertEqual(create.call_args.kwargs['reasoning_effort'], 'none')

    def test_other_models_do_not_receive_implicit_reasoning_parameter(self):
        client, create = self.client()
        DiagnosticModelRunner(client, 'other/model', 'other/model').generate_text('Return JSON')
        self.assertNotIn('reasoning_effort', create.call_args.kwargs)

    def test_preview_defaults_select_budget_model_for_both_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'cases.json'
            path.write_text(json.dumps([{'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG'}]))
            argv = ['preview', '--input', str(path), '--output-dir', str(root / 'out')]
            runner = SimpleNamespace(model_settings={'question_generation': {'reasoning_effort': 'low'}}, usage={})
            with patch('sys.argv', argv), patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}, clear=True), \
                    patch('openai.OpenAI'), patch.object(preview, 'DiagnosticModelRunner', return_value=runner) as factory, \
                    patch.object(preview, 'preview_cases', return_value=[]), contextlib.redirect_stdout(io.StringIO()):
                preview.main()
            self.assertEqual(factory.call_args.args[1:], (DEFAULT_MODEL, DEFAULT_MODEL))
            summary = json.loads((root / 'out/summary.json').read_text())
            self.assertEqual(summary['question_model'], DEFAULT_MODEL)
            self.assertEqual(summary['review_model'], DEFAULT_MODEL)
            self.assertEqual(summary['model_settings'], runner.model_settings)

    def test_changed_reasoning_settings_cannot_reuse_existing_probes(self):
        rows = [{'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG'}]
        empty = json.dumps({'claim_verification_questions': [], 'missing_information_questions': []})
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            run_dynamic_method(rows, lambda prompt: empty, Mock(), directory,
                               model_settings={'reasoning_effort': 'low'})
            before = (Path(directory) / 'diagnostic_results.json').read_bytes()
            generate, ask = Mock(), Mock()
            with self.assertRaisesRegex(ValueError, 'model request settings'):
                run_dynamic_method(rows, generate, ask, directory,
                                   model_settings={'reasoning_effort': 'none'})
            generate.assert_not_called()
            ask.assert_not_called()
            self.assertEqual(before, (Path(directory) / 'diagnostic_results.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
