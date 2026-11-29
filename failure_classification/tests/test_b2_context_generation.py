"""Original context reaches both B2 roles without leaking references or later experiments."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from Question_generation.B2.inputs import load_cases
from Question_generation.B2 import preview
from Question_generation.B2.dynamic_followup_q import generate_next_question, run_dynamic_method


def draft(question=None):
    return json.dumps({'claim_verification_questions': [question] if question else [],
                       'missing_information_questions': []})


def accepted(payload):
    return {'accepted': True, 'stop': False, 'factual_target': 'Partnership month',
            'reason': 'The answer may confuse a launch with the requested partnership. The question isolates the partnership month.'}


class B2ContextTests(unittest.TestCase):
    def load(self, row):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.json'
            path.write_text(json.dumps([row]), encoding='utf-8')
            return load_cases(path)[0]

    def case(self):
        return self.load({'case_id': 'method:c#2', 'question': 'When did Acme partner with Beta in 2022?',
            'answer': 'In February.', 'gold': 'SECRET GOLD',
            'contexts': ['A product launched in February. The partnership began in May 2022.'],
            'selected_passages': [{'id': 'doc:1', 'title': 'Events',
                'text': 'A product launched in February. The partnership began in May 2022.',
                'annotator_notes': 'SECRET NOTES'}],
            'retrieved_documents': [{'text': 'LATER EXPERIMENT'}],
            'retrieval_experiment': {'record': {'candidates': [{'text': 'LATER EXPERIMENT'}]}},
            'reranking_experiment': {'record': {'selected_passages': [{'text': 'LATER SELECTION'}]}},
            'failure_types': ['SECRET LABEL'], 'gold_documents': [{'text': 'SECRET REFERENCE'}]})

    def test_only_saved_selected_passages_enter_context(self):
        case = self.case()
        self.assertEqual(case['generation_context'], [{'chunk_id': 'doc:1', 'title': 'Events',
            'text': 'A product launched in February. The partnership began in May 2022.'}])
        self.assertEqual(case['context_provenance']['source_field'], 'selected_passages')
        payload = json.dumps(case)
        for secret in ('SECRET GOLD', 'SECRET NOTES', 'LATER EXPERIMENT', 'LATER SELECTION',
                       'SECRET LABEL', 'SECRET REFERENCE'):
            self.assertNotIn(secret, payload)

    def test_selected_context_conflict_is_not_silently_attached(self):
        row = {'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG',
               'selected_passages': [{'id': 'p', 'text': 'Recorded selection'}],
               'contexts': ['Different context']}
        with self.assertRaisesRegex(ValueError, 'disagree'):
            self.load(row)

    def test_unavailable_and_recorded_empty_context_remain_distinct(self):
        row = {'query_id': 'x', 'question': 'Q?', 'original_rag_answer': 'RAG'}
        self.assertIsNone(self.load({**row, 'generation_context': None})['generation_context'])
        self.assertEqual(self.load({**row, 'generation_context': []})['generation_context'], [])
        self.assertIsNone(self.load({**row, 'retrieval_experiment': {
            'record': {'selected_passages': [{'text': 'LATER'}]}}}).get('generation_context'))

    def test_jsonl_context_preserves_order_text_and_provenance_without_score_metadata(self):
        row = {'query_id': 'x', 'question': 'Q?', 'rag_answer_final': 'RAG', 'answer': 'SECRET GOLD',
               'reranked': [{'chunk_id': 'b', 'text': 'Second source first', 'score': 1, 'notes': 'SECRET'},
                            {'chunk_id': 'a', 'text': 'First source second', 'score': 0.9}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.jsonl'
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            case = load_cases(path)[0]
        self.assertEqual([p['chunk_id'] for p in case['generation_context']], ['b', 'a'])
        self.assertEqual(case['context_provenance']['source_field'], 'reranked')
        self.assertEqual(case['context_provenance']['historical_index_identity'], 'unverified')
        self.assertNotIn('SECRET', json.dumps(case))

    def test_generator_and_reviewer_receive_same_context_and_rejection_feedback(self):
        case = self.case()
        prompts, reviews = [], []
        outputs = iter([draft('What evidence supports the answer?'), draft('In which month of 2022, if any, did Acme partner with Beta?')])
        def generate(prompt):
            prompts.append(prompt)
            return next(outputs)
        def review(payload):
            reviews.append(payload)
            if len(reviews) == 1:
                return {'accepted': False, 'stop': False, 'factual_target': 'Unspecified evidence',
                        'reason': 'Isolate the event/date mismatch rather than requesting generic evidence.'}
            return accepted(payload)
        result = generate_next_question([], case['question'], case['original_rag_answer'], [], generate,
            review_question=review, original_context=case['generation_context'],
            context_provenance=case['context_provenance'])
        self.assertEqual(len(prompts), 2)
        self.assertIn('event/date mismatch', prompts[1])
        for prompt in prompts:
            context = prompt.split('<original_selected_context>\n', 1)[1].split('\n</original_selected_context>', 1)[0]
            self.assertEqual(json.loads(context), case['generation_context'])
            self.assertNotIn('SECRET', prompt)
            self.assertNotIn('LATER EXPERIMENT', prompt)
        self.assertEqual(reviews[0]['original_selected_context'], case['generation_context'])
        self.assertEqual(reviews[1]['context_provenance'], case['context_provenance'])
        self.assertIn('In which month', result['claim_verification_questions'][0])

    def test_preview_passes_context_to_both_roles_and_saves_it(self):
        case = self.case()
        seen = []
        runner = type('Runner', (), {})()
        runner.generate_text = lambda prompt: draft('In which month of 2022, if any, did Acme partner with Beta?')
        def review(payload):
            seen.append(payload)
            return accepted(payload)
        runner.review_question = review
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            records = preview.preview_cases([case], runner, directory)
        self.assertEqual(seen[0]['original_selected_context'], case['generation_context'])
        self.assertEqual(records[0]['generation_context'], case['generation_context'])

    def test_full_loop_retains_original_context_and_rejects_changed_evidence_on_resume(self):
        case = self.case()
        prompts, reviews = [], []
        def generate(prompt):
            prompts.append(prompt)
            return draft('In which month of 2022, if any, did Acme partner with Beta?') if len(prompts) == 1 else draft()
        def review(payload):
            reviews.append(payload)
            return accepted(payload)
        ask = Mock(return_value={'answer': 'The partnership began in May 2022.',
            'generation_context': [{'chunk_id': 'fresh', 'text': 'PROBE_ONLY_NOT_ORIGINAL'}]})
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            records = run_dynamic_method([case], generate, ask, directory, review_question=review)
            self.assertEqual(records[0]['generation_context'], case['generation_context'])
            self.assertEqual(reviews[0]['original_selected_context'], case['generation_context'])
            original_context = prompts[1].split('<original_selected_context>\n', 1)[1].split('\n</original_selected_context>', 1)[0]
            self.assertEqual(json.loads(original_context), case['generation_context'])
            self.assertNotIn('PROBE_ONLY_NOT_ORIGINAL', original_context)
            self.assertIn('The partnership began in May 2022.', prompts[1])
            ask.assert_called_once()
            before = (Path(directory) / 'diagnostic_results.json').read_bytes()
            new_generate, new_ask = Mock(), Mock()
            with self.assertRaisesRegex(ValueError, 'different original inputs'):
                run_dynamic_method([{**case, 'generation_context': []}], new_generate, new_ask,
                                   directory, review_question=review)
            new_generate.assert_not_called()
            new_ask.assert_not_called()
            self.assertEqual(before, (Path(directory) / 'diagnostic_results.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
