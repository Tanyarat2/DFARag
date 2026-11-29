"""Citation-invalid answers stay out of evidence and do not discard paid checkpoints."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import evidence_guided as b2, evidence_prompts as prompts
from Question_generation.B2.evidence_inputs import classifier_input
from Question_generation.B2.build_viewer import render_report
from .test_b2_evidence_guided import prepared, plan, assessment, FakeRunner, fake_classifier
from .test_b2_verification_recovery import verifier_with_replies


class AnswerRecoveryTests(unittest.TestCase):
    def test_whitespace_modified_quote_is_rejected_and_repair_can_copy_short_exact_quote(self):
        case = prepared()
        case['generation_context'][0]['text'] = 'Revenue is 10.  Costs are 6.'
        payload = b2.answer_payload(case, plan(), assessment())
        invalid = {'answer': 'Costs are 6.', 'abstained': False,
                   'evidence': [{'chunk_id': 'p', 'quote': 'Revenue is 10. Costs are 6.'}]}
        valid = dict(invalid, evidence=[{'chunk_id': 'p', 'quote': 'Costs are 6.'}])
        with self.assertRaises(ValueError):
            b2.validate_scoped_answer(invalid, payload)
        contract = b2.answer_repair_contract(payload, invalid)
        self.assertEqual(contract['invalid_citation_sources'][0]['exact_source_text'], case['generation_context'][0]['text'])
        runner, requests = verifier_with_replies([invalid, valid])
        result = runner.call_json('record_answer', prompts.ANSWER_PROMPT, payload,
                                  lambda v: b2.validate_scoped_answer(v, payload))
        self.assertEqual(result, valid)
        self.assertEqual(len(requests), 2)
        self.assertIn('EXACT-COPY REPAIR CONTRACT', requests[1])
        self.assertIn('Preserve repeated spaces', requests[1])
        # The invalid original response remains invalid; no quote canonicalization occurs.
        with self.assertRaises(ValueError):
            b2.validate_scoped_answer(invalid, payload)

    def test_unknown_ids_are_exposed_as_missing_sources_without_inventing_text(self):
        payload = b2.answer_payload(prepared(), plan(), assessment())
        contract = b2.answer_repair_contract(payload, {'evidence': [{'chunk_id': 'unknown', 'quote': 'invented'}]})
        self.assertIsNone(contract['invalid_citation_sources'][0]['exact_source_text'])
        self.assertNotIn('unknown', contract['allowed_record_ids'])
        self.assertEqual(b2.answer_repair_contract(payload, None)['invalid_citation_sources'], [])

    def test_resuming_invalid_answer_keeps_prior_paid_work_and_does_not_call_verifier_for_abstention(self):
        class Interrupted(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_answer' and payload['scope'] == 'original_answer':
                    raise RuntimeError('interrupted answer call')
                return super().call_json(role, prompt, payload, validator)
        invalid = {'answer': 'The original answer reports revenue.', 'abstained': False,
                   'evidence': [{'chunk_id': 'original_answer', 'quote': 'Not in the source'}]}
        answer_runner, requests = verifier_with_replies([invalid, invalid])
        class Resumed(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_verification':
                    raise AssertionError('No model answer was accepted, so do not spend a verifier call')
                if role == 'record_answer':
                    assert payload['scope'] == 'original_answer'
                    self.calls.append((role, copy.deepcopy(payload)))
                    return answer_runner.call_json(role, prompt, payload, validator)
                if role == 'question_generation':
                    assert len(payload['previous_diagnostic_turns']) == 2
                    assert payload['previous_diagnostic_turns'][1]['evidence_verification']['status'] == 'uncertain'
                    value = {'stop': True, 'reason': 'No additional distinct useful check remains.'}
                    validator(value)
                    return value
                return super().call_json(role, prompt, payload, validator)
        case = prepared()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'cases' / 'case_001'
            with self.assertRaisesRegex(RuntimeError, 'interrupted answer'):
                b2.run_case(case, Interrupted(), folder, classifier=fake_classifier)
            saved = json.loads((folder / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(len(saved['turns']), 1)
            self.assertIn('pending_question', saved)
            first = copy.deepcopy(saved['turns'][0])
            runner = Resumed()
            result = b2.run_case(case, runner, folder, classifier=fake_classifier)
            self.assertEqual(result['status'], 'complete')
            self.assertTrue(result['diagnostics_partial'])
            self.assertEqual(result['turns'][0], first)
            failed = result['turns'][1]
            self.assertEqual(failed['question'], saved['pending_question']['question'])
            self.assertTrue(failed['rag_trace']['abstained'])
            self.assertEqual(failed['rag_trace']['answer_evidence'], [])
            self.assertEqual(failed['evidence_verification']['status'], 'uncertain')
            self.assertEqual(failed['answer_validation_failure']['origin'], 'validator_abstention_not_model_answer')
            self.assertEqual(len(classifier_input(case, result['turns'])['probe_observations']), 1)
            audit = json.loads((folder / 'probe_2_answer_failure.json').read_text(encoding='utf-8'))
            self.assertEqual(len(audit['attempts']), 2)
            self.assertEqual(len(requests), 2)
            before = len(runner.calls)
            b2.run_case(case, runner, folder, classifier=fake_classifier)
            self.assertEqual(len(runner.calls), before)
            b2.collect_results(root, [case], 'dynamic')
            summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['answer_validation_failures'], 1)
            self.assertEqual(summary['verification_validation_failures'], 0)
            qa = json.loads((root / 'qa_results.json').read_text(encoding='utf-8'))
            self.assertEqual(qa[0]['questions'][1]['answer_validation_failure']['audit_file'], 'probe_2_answer_failure.json')
            page = render_report([{'conversation_id': 'c', 'answer_mode': b2.MODE, 'failed_turns': [result]}], {}, 'fixture')
            self.assertIn('Validator abstention · no accepted model answer', page)
            self.assertIn('Answer failed validation', page)

    def test_transport_failure_keeps_question_pending_without_an_administrative_answer(self):
        class Runner(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_answer':
                    raise RuntimeError('service unavailable')
                return super().call_json(role, prompt, payload, validator)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, 'service unavailable'):
                b2.run_case(prepared(), Runner(), temp, classifier=fake_classifier)
            record = json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(record['status'], 'error')
            self.assertIn('pending_question', record)
            self.assertEqual(record['turns'], [])

    def test_valid_model_abstention_still_receives_independent_verification(self):
        class Runner(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_answer':
                    value = {'answer': 'Cannot establish the requested fact.', 'abstained': True, 'evidence': []}
                elif role == 'record_verification':
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = {'status': 'uncertain', 'reason': 'The answer abstains.', 'evidence': []}
                elif role == 'question_generation' and payload['previous_diagnostic_turns']:
                    value = {'stop': True, 'reason': 'No further useful scope available.'}
                else:
                    return super().call_json(role, prompt, payload, validator)
                validator(value)
                return value
        runner = Runner()
        with tempfile.TemporaryDirectory() as temp:
            result = b2.run_case(prepared(), runner, temp, classifier=fake_classifier)
        self.assertNotIn('answer_validation_failure', result['turns'][0])
        self.assertEqual(sum(role == 'record_verification' for role, _ in runner.calls), 1)

    def test_known_answer_recovery_upgrade_preserves_all_experimental_settings(self):
        old = {'implementation_sha256': next(iter(b2.ANSWER_RECOVERABLE_IMPLEMENTATIONS)),
               'inputs_sha256': 'same', 'model_settings': {'model': 'same'}, 'max_questions': 6}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'manifest.json'
            path.write_text(json.dumps(old), encoding='utf-8')
            with self.assertRaises(ValueError):
                b2.check_manifest_compatibility(path, dict(old, implementation_sha256='new', max_questions=3))
            self.assertTrue(b2.check_manifest_compatibility(path, dict(old, implementation_sha256='new')))
            history = json.loads((path.parent / 'compatibility_history.json').read_text(encoding='utf-8'))
            self.assertEqual(history[0]['previous_manifest'], old)
            self.assertIn('administrative abstention', history[0]['reason'])


if __name__ == '__main__':
    unittest.main()
