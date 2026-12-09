import json
import unittest

from Question_generation.B2.dynamic_followup_q import build_prompt, build_review_input, generate_next_question


class StopReviewTests(unittest.TestCase):
    def previous(self):
        return [{
            'category': 'claim_verification_questions', 'question': 'What event removes the backup?',
            'response': 'Deployment deletion.',
            'question_source': {'diagnostic_plan': {'original_target': {
                'kind': 'claim', 'quote': 'Keys delete backups.'},
                'expected_new_evidence': 'Which event removes backups.'}},
            'evidence_verification': {'claims': [], 'unresolved': ['The 90-day claim remains untested.']},
        }]

    def test_planner_and_reviewer_receive_previous_diagnostic_plan(self):
        previous = self.previous()
        prompt = build_prompt([], 'What happens?', 'Keys delete backups.', previous)
        self.assertIn('Which event removes backups.', prompt)
        payload = build_review_input([], 'What happens?', 'Keys delete backups.', previous, 'claim_verification_questions', 'When?')
        self.assertIn('question_source', payload['previous_diagnostic_turns'][0])

    def test_empty_draft_needs_review_and_rejected_stop_reaches_planner(self):
        prompts, reviews, decisions = [], [], []
        def generate(prompt):
            prompts.append(prompt)
            return json.dumps({'claim_verification_questions': [], 'missing_information_questions': []})
        def review(payload):
            reviews.append(payload)
            stop = len(reviews) > 1
            return {'accepted': False, 'stop': stop, 'factual_target': 'Time scope',
                    'reason': 'Inspect the 90-day claim.' if not stop else 'Remaining gap requires original trace.'}
        result = generate_next_question(
            [], 'What happens?', 'Keys delete backups.', self.previous(), generate,
            review_question=review, review_decisions=decisions,
            trace_evidence={'policy': 'selected_first_v1', 'interview_version': 'v3',
                            'record_question_source': False})
        self.assertFalse(any(result.values()))
        self.assertEqual(len(reviews), 2)
        self.assertTrue(all(payload['stop_proposal'] for payload in reviews))
        self.assertIn('Inspect the 90-day claim.', prompts[1])
        self.assertEqual([d['stop'] for d in decisions], [False, True])
