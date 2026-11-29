"""Invalid verifier replies must stay untrusted without discarding paid Q&A."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import evidence_guided as b2, evidence_prompts as prompts
from Question_generation.B2.evidence_inputs import classifier_input
from Question_generation.B2.evidence_routing import selection_gate
from Question_generation.B2.build_viewer import render_report
from .test_b2_evidence_guided import prepared, plan, assessment, FakeRunner, fake_classifier
from .test_b2_stage_evidence import prepared_stage, stage_plan, StageRunner


def verifier_payload():
    payload = b2.answer_payload(prepared_stage(), stage_plan('experiment_selection'), assessment())
    payload['proposed_answer'] = {'answer': 'Equivalent cost evidence was selected.', 'abstained': False,
        'evidence': [{'chunk_id': 'original_question:current_question', 'quote': 'costs'},
                     {'chunk_id': 'experiment_retrieved:r1', 'quote': 'costs are 6.'},
                     {'chunk_id': 'experiment_selected:r3', 'quote': 'costs are 6.'}]}
    return payload


def good_verification(payload):
    return {'status': 'supported', 'reason': 'The selected record gives the requested costs.',
            'evidence': copy.deepcopy(payload['proposed_answer']['evidence']),
            'finding': {'kind': 'selection', 'coverage': 'sufficient', 'missing_information': '',
                        'useful_passage_ids': ['experiment_selected:r3'], 'reason': 'Costs are explicit.'}}


def verifier_with_replies(replies):
    runner = b2.EvidenceGuidedRunner(None, 'test', 'test', 'test', 'test')
    requests = []
    iterator = iter(replies)
    def text(role, prompt, limit=None):
        requests.append(prompt)
        return json.dumps(next(iterator)), {'request_hash': f'request-{len(requests)}', 'cache_hit': True, 'usage': {}}
    runner._text = text
    return runner, requests


class VerificationRecoveryTests(unittest.TestCase):
    def test_error_names_missing_source_and_strict_validation_stays_enabled(self):
        payload = verifier_payload()
        value = good_verification(payload)
        value['evidence'] = value['evidence'][1:]
        with self.assertRaises(ValueError) as caught:
            b2.validate_verification(value, payload['proposed_answer'], payload['scoped_records'], payload)
        self.assertEqual(str(caught.exception).split('missing: ')[1], 'original_question')
        self.assertEqual(b2.required_comparison_sources(payload),
                         {'original_question', 'experiment_retrieved', 'experiment_selected'})

    def test_repair_receives_ids_required_sources_and_candidate_quotes_without_auto_acceptance(self):
        payload = verifier_payload()
        invalid = good_verification(payload)
        invalid['evidence'].append({'chunk_id': 'proposed_answer', 'quote': 'Costs are explicit.'})
        good = good_verification(payload)
        runner, requests = verifier_with_replies([invalid, good])
        result = runner.call_json('record_verification', prompts.VERIFY_PROMPT, payload,
            lambda v: b2.validate_verification(v, payload['proposed_answer'], payload['scoped_records'], payload))
        self.assertEqual(result, good)
        self.assertEqual(len(requests), 2)
        self.assertIn('CITATION REPAIR CONTRACT', requests[1])
        self.assertIn('original_question:current_question', requests[1])
        self.assertIn('required_sources_for_supported_comparison', requests[1])
        self.assertIn('proposed_answer is not a citeable source', requests[1])

    def test_exhaustion_raises_typed_error_with_raw_replies_and_cache_metadata(self):
        payload = verifier_payload()
        invalid = good_verification(payload)
        invalid['evidence'] = invalid['evidence'][1:]
        runner, requests = verifier_with_replies([invalid, invalid])
        with self.assertRaises(b2.InvalidDiagnosticOutput) as caught:
            runner.call_json('record_verification', prompts.VERIFY_PROMPT, payload,
                lambda v: b2.validate_verification(v, payload['proposed_answer'], payload['scoped_records'], payload))
        self.assertEqual(len(requests), 2)
        self.assertEqual(caught.exception.role, 'record_verification')
        self.assertEqual(len(caught.exception.attempts), 2)
        self.assertTrue(caught.exception.attempts[0]['cache_hit'])
        self.assertEqual(json.loads(caught.exception.attempts[1]['raw']), invalid)

    def test_invalid_selection_verifier_finishes_case_with_audit_and_no_replayed_answers(self):
        payload = verifier_payload()
        invalid = good_verification(payload)
        invalid['evidence'] = invalid['evidence'][1:]
        verifier, requests = verifier_with_replies([invalid, invalid])
        class Runner(StageRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_verification' and payload['scope'] == 'experiment_selection':
                    self.calls.append((role, copy.deepcopy(payload)))
                    return verifier.call_json(role, prompt, payload, validator)
                return super().call_json(role, prompt, payload, validator)
        runner = Runner()
        case = prepared_stage()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / 'cases' / 'case_001'
            record = b2.run_case(case, runner, directory, budget=6, classifier=fake_classifier)
            self.assertEqual(record['status'], 'complete')
            self.assertTrue(record['diagnostics_partial'])
            self.assertEqual(record['turns'][0]['evidence_verification']['status'], 'supported')
            failed = record['turns'][1]
            self.assertEqual(failed['evidence_verification']['status'], 'uncertain')
            self.assertEqual(failed['evidence_verification']['finding']['coverage'], 'unknown')
            audit = json.loads((directory / 'probe_2_verification_failure.json').read_text(encoding='utf-8'))
            self.assertEqual(audit['origin'], 'validator_fallback_not_model_verdict')
            self.assertEqual(len(audit['attempts']), 2)
            self.assertEqual(sum(role == 'record_answer' for role, _ in runner.calls), 2)
            before = len(runner.calls)
            b2.run_case(case, runner, directory, budget=6, classifier=fake_classifier)
            self.assertEqual(len(runner.calls), before)
            b2.collect_results(root, [case], 'dynamic')
            self.assertEqual(json.loads((root / 'summary.json').read_text(encoding='utf-8'))['verification_validation_failures'], 1)
            compact = json.loads((root / 'qa_results.json').read_text(encoding='utf-8'))
            self.assertEqual(compact[0]['questions'][1]['verification_validation_failure']['audit_file'], 'probe_2_verification_failure.json')
            page = render_report([{'conversation_id': 'c', 'answer_mode': b2.MODE, 'failed_turns': [record]}], {}, 'fixture')
            self.assertIn('Some diagnostic evidence remains unverified', page)
            self.assertIn('validator, not accepted as a model finding', page)
            self.assertNotIn('No further draft was accepted', page)

    def test_fallbacks_validate_for_each_scope_and_never_unlock_retrieval(self):
        for scope in ('experiment_retrieval', 'experiment_selection', 'turn_alignment', 'answer_support'):
            payload = b2.answer_payload(prepared_stage(), dict(plan(), scope=scope), assessment())
            fallback = b2.uncertain_verification(payload)
            answer = {'answer': 'Unverified answer.', 'abstained': False, 'evidence': []}
            b2.validate_verification(fallback, answer, payload['scoped_records'], payload)
            if scope == 'experiment_retrieval':
                turn = {'target_id': 't1', 'evidence_scope': scope, 'evidence_verification': fallback}
                self.assertFalse(selection_gate([turn], 't1', 'experiment_selection')[0])

    def test_resume_reuses_saved_questions_answers_and_prior_verification(self):
        class Interrupted(StageRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_verification' and payload['scope'] == 'experiment_selection':
                    raise RuntimeError('interrupted verifier')
                return super().call_json(role, prompt, payload, validator)
        class Resumed(StageRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_answer':
                    raise AssertionError('Saved answers must not be regenerated')
                if role == 'record_verification':
                    assert payload['scope'] == 'experiment_selection'
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'missing original_question'}])
                return super().call_json(role, prompt, payload, validator)
        case = prepared_stage()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, 'interrupted verifier'):
                b2.run_case(case, Interrupted(), temp, budget=6, classifier=fake_classifier)
            saved = json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(len(saved['turns']), 2)
            first = copy.deepcopy(saved['turns'][0])
            second_answer = copy.deepcopy(saved['turns'][1]['rag_trace'])
            result = b2.run_case(case, Resumed(), temp, budget=6, classifier=fake_classifier)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['turns'][0], first)
            self.assertEqual(result['turns'][1]['rag_trace'], second_answer)
            self.assertEqual(result['turns'][1]['question'], saved['turns'][1]['question'])
            self.assertEqual(result['turns'][1]['evidence_verification']['status'], 'uncertain')

    def test_unverified_original_answer_is_excluded_and_other_exceptions_stay_retryable(self):
        class Runner(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'record_verification':
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Missing evidence'}])
                if role == 'question_generation' and payload['previous_diagnostic_turns']:
                    value = {'stop': True, 'reason': 'No additional useful check available.'}
                    validator(value)
                    return value
                return super().call_json(role, prompt, payload, validator)
        case = prepared()
        with tempfile.TemporaryDirectory() as temp:
            result = b2.run_case(case, Runner(), temp, classifier=fake_classifier)
            self.assertEqual(classifier_input(case, result['turns'])['probe_observations'], [])
            self.assertTrue(result['diagnostics_partial'])
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, 'temporary verification'):
                b2.run_case(case, FakeRunner(fail_verify=True), temp, classifier=fake_classifier)
            saved = json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['status'], 'error')
            self.assertNotIn('evidence_verification', saved['turns'][0])

    def test_known_verifier_recovery_manifest_upgrade_is_audited_and_cannot_change_settings(self):
        old = {'implementation_sha256': next(iter(b2.VERIFICATION_RECOVERABLE_IMPLEMENTATIONS)),
               'model_settings': {'record_verification': {'model': 'same', 'prompt_sha256': 'same'}},
               'inputs_sha256': 'same', 'diagnostic_protocol': 'conditional_evidence_v1', 'max_questions': 6}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'manifest.json'
            path.write_text(json.dumps(old), encoding='utf-8')
            with self.assertRaises(ValueError):
                b2.check_manifest_compatibility(path, dict(old, implementation_sha256='new', max_questions=3))
            current = dict(old, implementation_sha256='new')
            self.assertTrue(b2.check_manifest_compatibility(path, current))
            audit = json.loads((path.parent / 'compatibility_history.json').read_text(encoding='utf-8'))
            self.assertEqual(audit[0]['previous_manifest'], old)
            self.assertIn('No evidence rule is relaxed', audit[0]['reason'])


if __name__ == '__main__':
    unittest.main()
