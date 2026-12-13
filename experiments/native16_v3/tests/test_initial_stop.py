"""A supported original answer must not force a drifting follow-up question."""
import copy
from pathlib import Path
import tempfile
import unittest

from test_protocol import CASE, INTENT, META
from contracts import validate_question
from interview import interview


def stop():
    return {'stop': True, 'reason': 'Selected evidence already covers the complete user requirement.',
            'stop_basis': 'original_answer_fully_supported',
            'requirement_support': [{'requirement_id': 'R1', 'citations': [
                {'ref': 'context_1', 'quote': 'Metric A counts messages, not hosts.'}]}]}


class InitialStopTests(unittest.TestCase):
    def test_adaptive_stop_requires_exact_selected_evidence_for_every_requirement(self):
        validate_question(stop(), INTENT, CASE, [], allow_initial_stop=True)
        for change in ('missing_requirement', 'wrong_scope', 'nonexact_quote'):
            value = stop()
            if change == 'missing_requirement': value['requirement_support'] = []
            if change == 'wrong_scope': value['requirement_support'][0]['citations'] = [{'ref': 'answer', 'quote': CASE['original_rag_answer']}]
            if change == 'nonexact_quote': value['requirement_support'][0]['citations'][0]['quote'] = 'Invented evidence'
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_question(value, INTENT, CASE, [], allow_initial_stop=True)

    def test_static_initial_stop_remains_invalid(self):
        with self.assertRaisesRegex(ValueError, 'Cannot stop'):
            validate_question(stop(), INTENT, CASE, [])

    def test_initial_stop_without_evidence_contract_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_question({'stop': True, 'reason': 'Already covered'}, INTENT, CASE, [], allow_initial_stop=True)

    def test_initial_stop_saves_complete_zero_probe_interview_without_native_call(self):
        class StopModel:
            def ask(self, role, stage, prompt, validate, **kwargs):
                return validate(stop())
        def answerer_factory():
            def answer(question):
                raise AssertionError('A supported original answer must not force a probe')
            return answer
        with tempfile.TemporaryDirectory() as directory:
            record = interview(CASE, META, INTENT, 'b2', Path(directory), StopModel(), answerer_factory)
            self.assertEqual(record['status'], 'complete')
            self.assertEqual(record['answered_probe_count'], 0)
            self.assertTrue(record['original_evidence_only_stop'])
            resumed = interview(CASE, META, INTENT, 'b2', Path(directory), StopModel(), answerer_factory)
            self.assertEqual(resumed, record)


if __name__ == '__main__':
    unittest.main()
