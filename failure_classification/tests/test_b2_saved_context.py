"""Saved-context B2 collects adaptive Q&A without claiming fresh RAG execution."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Question_generation.B2 import saved_context as pilot
from Question_generation.B2.dynamic_followup_q import REVIEWER_PROMPT, run_dynamic_method
from Question_generation.B2.model_defaults import DEFAULT_MODEL


def row(cid, turn=1):
    return {'case_id': f'Raptor:{cid}#{turn}', 'id': cid, 'turn': turn, 'method': 'Raptor',
            'question': 'What are revenue, costs and profit?', 'answer': 'A failed answer.',
            'gold': 'SECRET GOLD', 'history': [], 'failure_types': ['SECRET LABEL'],
            'selected_passages': [{'id': 'p1', 'text': 'Revenue is 10. Costs are 6. Profit is 4.'}],
            'contexts': ['Revenue is 10. Costs are 6. Profit is 4.'],
            'retrieval_experiment': {'record': {'candidates': [{'text': 'LATER EXPERIMENT'}]}}}


def fake_client():
    prompts = []
    def create(**request):
        prompt = request['messages'][0]['content']
        prompts.append(prompt)
        if prompt.startswith(pilot.ANSWER_PROMPT):
            payload = json.loads(prompt.split('\nINPUT DATA:\n', 1)[1])
            answer = {'answer': 'The saved passage states revenue 10, costs 6 and profit 4.',
                      'abstained': False, 'evidence': [{'chunk_id': 'p1',
                          'quote': 'Revenue is 10. Costs are 6. Profit is 4.'}]}
            assert len(payload['previous_diagnostic_turns']) <= 2
        elif prompt.startswith(REVIEWER_PROMPT):
            answer = {'accepted': True, 'stop': False,
                      'reason': 'Tests an unmet requested quantity.', 'factual_target': 'A quantity'}
        else:
            previous = json.loads(prompt.split('<previous_diagnostic_turns>\n', 1)[1]
                                  .split('\n</previous_diagnostic_turns>', 1)[0])
            questions = ['What revenue is reported?', 'What costs are reported?', 'What profit is reported?']
            answer = {'claim_verification_questions': [],
                      'missing_information_questions': [questions[len(previous)]]}
        return SimpleNamespace(model=DEFAULT_MODEL,
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))])
    create_mock = Mock(side_effect=create)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
    return client, create_mock, prompts


class SavedContextTests(unittest.TestCase):
    def test_selection_counts_conversations_not_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Raptor.json'
            path.write_text(json.dumps([row('a'), row('a', 2), row('b'), row('c'), row('d')]))
            cases, selection = pilot.select_conversations(path, 3)
        self.assertEqual(len(cases), 4)
        self.assertEqual({s['conversation_id'] for s in selection}, {'a', 'b', 'c'})
        self.assertNotIn('SECRET', json.dumps(cases))
        self.assertNotIn('LATER EXPERIMENT', json.dumps(cases))

    def test_answers_require_exact_evidence_or_explicit_abstention(self):
        docs = [{'chunk_id': 'p', 'text': 'A known fact.'}]
        self.assertTrue(pilot.validate_answer(json.dumps({
            'answer': 'The passages cannot establish that.', 'abstained': True, 'evidence': []}), docs)['abstained'])
        for evidence in ([], [{'chunk_id': 'p', 'quote': 'Invented fact.'}],
                         [{'chunk_id': 'wrong', 'quote': 'A known fact.'}]):
            with self.assertRaises(ValueError):
                pilot.validate_answer(json.dumps({'answer': 'A fact.', 'abstained': False, 'evidence': evidence}), docs)

    def test_full_loop_adapts_and_resumes_without_reasking_successful_probes(self):
        client, create, prompts = fake_client()
        runner = pilot.SavedContextModelRunner(client, DEFAULT_MODEL, DEFAULT_MODEL, DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a')]))
            cases, _ = pilot.select_conversations(source, 1)
            checkpoint = root / 'out/diagnostic_results.json'
            answerer = pilot.SavedContextAnswerer(cases[0], runner, checkpoint, 'Raptor')
            kwargs = dict(generation_model=DEFAULT_MODEL, review_question=runner.review_question,
                          reviewer_model=DEFAULT_MODEL, model_settings=runner.model_settings)
            records = run_dynamic_method(cases, runner.generate_text, answerer, checkpoint.parent, **kwargs)
            self.assertEqual(len(records[0]['turns']), 3)
            self.assertEqual(create.call_count, 9)
            for turn in records[0]['turns']:
                self.assertTrue(turn['response'])
                self.assertFalse(turn['rag_trace']['fresh_retrieval'])
                self.assertEqual(turn['rag_trace']['answer_mode'], 'saved_context')
            self.assertIn('The saved passage states revenue', prompts[3])
            self.assertEqual(runner.usage['saved_context_answer']['api_calls'], 3)
            run_dynamic_method(cases, runner.generate_text, answerer, checkpoint.parent, **kwargs)
            self.assertEqual(create.call_count, 9)
        self.assertFalse(any('SECRET' in p or 'LATER EXPERIMENT' in p for p in prompts))

    def test_three_conversation_cli_writes_compact_qa_and_provenance(self):
        client, create, _ = fake_client()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a'), row('b'), row('c')]))
            argv = ['saved_context', '--input', str(source), '--output-dir', str(root / 'out')]
            with patch('sys.argv', argv), patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test'}, clear=True), \
                    patch('openai.OpenAI') as factory, contextlib.redirect_stdout(io.StringIO()):
                factory.return_value.__enter__.return_value = client
                pilot.main()
            summary = json.loads((root / 'out/summary.json').read_text())
            compact = json.loads((root / 'out/qa_results.json').read_text())
            self.assertEqual(summary['selected_conversations'], 3)
            self.assertEqual(summary['completed_probes'], 9)
            self.assertFalse(summary['fresh_retrieval'])
            self.assertEqual(len(compact), 3)
            self.assertEqual(len(compact[0]['failed_turns'][0]['diagnostic_qa']), 3)
            self.assertIn('answer', compact[0]['failed_turns'][0]['diagnostic_qa'][0])
            self.assertEqual(create.call_count, 27)

    def test_dry_run_prepares_inputs_without_fabricated_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a'), row('b'), row('c')]))
            argv = ['saved_context', '--input', str(source), '--output-dir', str(root / 'out'), '--dry-run']
            with patch('sys.argv', argv), patch.dict('os.environ', {}, clear=True), \
                    patch('openai.OpenAI') as client, contextlib.redirect_stdout(io.StringIO()):
                pilot.main()
            client.assert_not_called()
            self.assertEqual(len(json.loads((root / 'out/inputs.json').read_text())), 3)
            self.assertFalse((root / 'out/qa_results.json').exists())


if __name__ == '__main__':
    unittest.main()
