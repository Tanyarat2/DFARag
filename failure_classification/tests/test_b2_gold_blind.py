"""Prevent direct and indirect oracle leakage across real interview boundaries."""
import copy
import json
import tempfile
import unittest

from Question_generation.B2 import evidence_guided as b2, type_coverage
from Question_generation.B2.observed_evidence import blind_observations, observed_case
from Question_generation.B2.type_checks import evidence_pack, initial_coverage
from .test_b2_type_coverage import Runner, prepared_types
from .test_b2_evidence_guided import FakeRunner, fake_classifier


class JudgeCanaryRunner(Runner):
    def __init__(self, verdict):
        super().__init__()
        self.verdict = verdict

    def call_json(self, role, prompt, payload, validator):
        value = super().call_json(role, prompt, payload, validator)
        if role == 'record_verification':
            value['reason'] = 'SECRET JUDGE FEEDBACK'
            value['finding'].update(result=self.verdict, reason='SECRET JUDGE FINDING')
        return value


class GoldBlindTests(unittest.TestCase):
    def test_all_types_blind_inputs_do_not_change_with_gold_or_judge_verdicts(self):
        calls = []
        for variant, verdict in [('A', 'not_supported'), ('B', 'unknown')]:
            case = prepared_types()
            case['reference_answer'] = 'SECRET GOLD ANSWER ' + variant
            for doc in case['reference_documents']:
                doc['text'] = 'SECRET GOLD DOCUMENT ' + variant
            case['reference_answerability'] = 'ANSWERABLE' if variant == 'A' else 'UNANSWERABLE'
            case['stage_audit']['original']['metrics'] = {'reference_ids': ['SECRET METRICS ' + variant]}
            runner = JudgeCanaryRunner(verdict)
            with tempfile.TemporaryDirectory() as temp:
                type_coverage.run_case(case, runner, temp, budget=16)
            blind = [(role, payload) for role, payload in runner.calls if role != 'record_verification']
            self.assertNotIn('SECRET', json.dumps(blind))
            self.assertNotIn('reference_answerability', json.dumps(blind))
            self.assertNotIn('evidence_verification', json.dumps(blind))
            judges = [p for role, p in runner.calls if role == 'record_verification']
            self.assertIn('SECRET GOLD ANSWER ' + variant, json.dumps(judges))
            self.assertIn('SECRET GOLD DOCUMENT ' + variant, json.dumps(judges))
            followup = next(p for role, p in blind if role == 'question_generation' and p['code'] == 'E5')
            self.assertEqual(followup['previous_diagnostic_observations'][0]['check_code'], 'E4')
            calls.append(blind)
        # Both the gold content AND evaluator verdict changed. The complete
        # interviewer/reviewer/answerer trajectories nevertheless stayed equal.
        self.assertEqual(calls[0], calls[1])

    def test_reference_availability_does_not_choose_which_types_get_questions(self):
        case = prepared_types()
        before = initial_coverage(case)
        case.update(reference_documents=None, reference_answer=None, reference_answerability=None)
        self.assertEqual(initial_coverage(case), before)
        for code in before:
            pack = evidence_pack(case, code, include_references=False)
            self.assertNotIn('reference_answerability', pack)
            self.assertFalse(any(p['source'].startswith('reference_') for p in pack['scoped_records']))

    def test_targeted_interview_is_blind_but_final_classifier_retains_gold(self):
        case = prepared_types()
        runner = FakeRunner()
        evaluated = []
        def classifier(full_case, turns, runner, strategy, directory):
            evaluated.append(copy.deepcopy(full_case))
            return fake_classifier(full_case, turns, runner, strategy, directory)
        with tempfile.TemporaryDirectory() as temp:
            b2.run_case(case, runner, temp, budget=3, classifier=classifier)
        for secret in ('SECRET REFERENCE ANSWER', 'reference_answerability', 'reference_ids', 'reference_recall'):
            self.assertNotIn(secret, json.dumps(runner.calls))
        self.assertEqual(evaluated[0]['reference_answer'], case['reference_answer'])
        self.assertEqual(evaluated[0]['reference_documents'], case['reference_documents'])

    def test_feedback_keeps_abstentions_without_reading_evaluator_status(self):
        turns = [{'question': 'Any support?', 'response': 'Insufficient evidence.',
                  'rag_trace': {'abstained': True, 'answer_evidence': []},
                  'evidence_verification': {'status': 'unsupported', 'reason': 'SECRET JUDGE'}}]
        result = blind_observations(turns)
        self.assertTrue(result[0]['abstained'])
        self.assertNotIn('SECRET', json.dumps(result))
        turns[0]['answer_validation_failure'] = {'error': 'No valid answer'}
        self.assertEqual(blind_observations(turns), [])

    def test_projection_removes_nested_gold_metrics_and_preserves_observed_overlap(self):
        case = prepared_types()
        original = copy.deepcopy(case)
        case['generation_context'][0]['gold_match'] = 'SECRET MATCH'
        blind = observed_case(case)
        self.assertNotIn('SECRET', json.dumps(blind))
        self.assertNotIn('metrics', blind['stage_audit']['original'])
        self.assertEqual(blind['generation_context'], original['generation_context'])
        self.assertNotIn('reference_documents', blind)


if __name__ == '__main__':
    unittest.main()
