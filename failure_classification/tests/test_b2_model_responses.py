"""Gateway envelope failures must preserve usage, valid cache and pending work."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Question_generation.B2.dynamic_followup_q import DiagnosticModelRunner
from Question_generation.B2.evidence_guided import EvidenceGuidedRunner
from Question_generation.B2.model_response import InvalidModelResponse
from Question_generation.B2 import evidence_only as engine, resume_compatibility as compat
from .test_b2_evidence_only import Runner, case, row


def client(*responses):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=responses))))


def completion(content='{"ok":true}', **kwargs):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, refusal=None),
                                                   finish_reason=kwargs.get('finish_reason', 'stop'))],
                           usage=kwargs.get('usage'), model='response-model')


class ModelResponseTests(unittest.TestCase):
    def runner(self, *responses):
        return DiagnosticModelRunner(client(*responses), 'stub', 'stub')

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_missing_choices_retries_and_accounts_for_both_responses(self, sleep):
        broken = SimpleNamespace(choices=None, usage=SimpleNamespace(prompt_tokens=7, completion_tokens=0, total_tokens=7))
        runner = self.runner(broken, completion(usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)))
        updates = []
        runner.on_usage = lambda value: updates.append(copy.deepcopy(value))
        self.assertEqual(runner.generate_text('private prompt'), '{"ok":true}')
        self.assertEqual(runner.usage['question_generation']['api_calls'], 2)
        self.assertEqual(runner.usage['question_generation']['api_errors'], 1)
        self.assertEqual(runner.usage['question_generation']['total_tokens'], 12)
        self.assertEqual(len(updates), 2)
        sleep.assert_called_once_with(0.5)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_persistent_malformed_responses_stop_after_three_requests(self, sleep):
        runner = self.runner(None, {'choices': []}, SimpleNamespace(choices=None))
        with self.assertRaisesRegex(InvalidModelResponse, 'missing or empty completion choices') as error:
            runner.generate_text('SECRET PROMPT')
        self.assertNotIn('SECRET PROMPT', str(error.exception))
        self.assertEqual(runner.client.chat.completions.create.call_count, 3)
        self.assertEqual(runner.usage['question_generation']['api_errors'], 3)
        self.assertEqual(sleep.call_count, 2)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_embedded_provider_quota_error_fails_without_retry_or_sensitive_body(self, sleep):
        runner = self.runner({'choices': None, 'error': {'code': 402, 'message': 'SECRET KEY AND PROMPT'}})
        with self.assertRaisesRegex(InvalidModelResponse, 'provider code 402') as error:
            runner.generate_text('unused')
        self.assertNotIn('SECRET', str(error.exception))
        self.assertFalse(error.exception.retryable)
        sleep.assert_not_called()
        self.assertEqual(runner.client.chat.completions.create.call_count, 1)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_transient_embedded_provider_error_can_recover(self, sleep):
        runner = self.runner(SimpleNamespace(choices=None, model_extra={'error': {'code': 502}}), completion())
        self.assertEqual(runner.generate_text('unused'), '{"ok":true}')
        self.assertEqual(runner.usage['question_generation']['api_errors'], 1)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_empty_message_retries_but_reasoning_only_token_limit_does_not(self, sleep):
        runner = self.runner(completion(content=None), completion())
        self.assertEqual(runner.generate_text('unused'), '{"ok":true}')
        runner = self.runner(completion(content=None, finish_reason='length'))
        with self.assertRaisesRegex(InvalidModelResponse, 'token limit reached'):
            runner.generate_text('unused')
        self.assertEqual(runner.client.chat.completions.create.call_count, 1)

    def test_missing_usage_is_valid_and_sdk_errors_are_not_retried_twice(self):
        runner = self.runner(completion())
        self.assertEqual(runner.generate_text('unused'), '{"ok":true}')
        self.assertEqual(runner.usage['question_generation']['total_tokens'], 0)
        runner = self.runner(ConnectionError('offline'))
        updates = []
        runner.on_usage = lambda value: updates.append(copy.deepcopy(value))
        with self.assertRaises(ConnectionError):
            runner.generate_text('unused')
        self.assertEqual(runner.client.chat.completions.create.call_count, 1)
        self.assertEqual(updates[0]['question_generation']['api_errors'], 1)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_only_successful_text_enters_cache_and_is_reused(self, sleep):
        with tempfile.TemporaryDirectory() as temp:
            runner = EvidenceGuidedRunner(client(SimpleNamespace(choices=None), completion()),
                'stub', 'stub', 'stub', 'stub', output=temp)
            first, _ = runner._text('question_generation', 'private request')
            second, info = runner._text('question_generation', 'private request')
            self.assertEqual(first, second)
            self.assertTrue(info['cache_hit'])
            self.assertEqual(runner.client.chat.completions.create.call_count, 2)
            self.assertEqual(len(runner.cache), 1)
            self.assertEqual(len(json.loads((Path(temp) / 'request_cache.json').read_text())), 1)

    @patch('Question_generation.B2.dynamic_followup_q.time.sleep')
    def test_failed_envelopes_are_never_cached(self, sleep):
        with tempfile.TemporaryDirectory() as temp:
            runner = EvidenceGuidedRunner(client(None, None, None), 'stub', 'stub', 'stub', 'stub', output=temp)
            with self.assertRaises(InvalidModelResponse):
                runner._text('question_generation', 'private request')
            self.assertEqual(runner.cache, {})
            self.assertFalse((Path(temp) / 'request_cache.json').exists())


class ResumeResponseFailureTests(unittest.TestCase):
    def failed_case(self, temp):
        class BrokenPlanner(Runner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'question_generation':
                    raise InvalidModelResponse(role, 'stub', 'missing or empty completion choices')
                return super().call_json(role, prompt, payload, validator)
        with self.assertRaises(InvalidModelResponse):
            engine.run_case(case(), BrokenPlanner(), temp, budget=1)
        return json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))

    def test_transport_failure_restores_unfinished_base_and_generation_target(self):
        with tempfile.TemporaryDirectory() as temp:
            failed = self.failed_case(temp)
            self.assertEqual(failed['base_stages_attempted'], [])
            self.assertEqual(failed['generation_targets_attempted'], [])
            self.assertTrue(failed['upstream_matrices'])
            runner = Runner()
            record = engine.run_case(case(), runner, temp, budget=1)
            self.assertFalse(any(role == 'upstream_coverage' for role, _ in runner.calls))
            self.assertEqual(record['turns'][0]['probe_target'], 'claim_grounding')

    def test_legacy_none_choices_checkpoint_retries_the_unaccepted_generation_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            failed = self.failed_case(temp)
            failed.update(base_stages_attempted=['Generation'], generation_targets_attempted=['claim_grounding'],
                          error="TypeError: 'NoneType' object is not subscriptable")
            (Path(temp) / 'record.json').write_text(json.dumps(failed), encoding='utf-8')
            record = engine.run_case(case(), Runner(), temp, budget=1)
            self.assertEqual(record['turns'][0]['probe_target'], 'claim_grounding')
            self.assertEqual(len(record['resume_repairs']), 1)

    def test_manifest_upgrade_is_pinned_and_preserves_inference_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / 'source.json', root / 'run'
            source.write_text(json.dumps([row()]), encoding='utf-8')
            args = SimpleNamespace(input=source, output_dir=output, conversations=1, conversation_id=None,
                include_saved_experiment=True, strategy='dynamic', max_questions=1, model='stub',
                review_model=None, answer_model=None, classifier_model=None, reasoning_effort=None, dry_run=True)
            with patch('builtins.print'):
                engine.main_from_args(args)
            path = output / 'manifest.json'
            current = json.loads(path.read_text(encoding='utf-8'))
            legacy = {**current, 'implementation_sha256': compat.LEGACY_V6_HASH}
            transport_only = {**current, 'implementation_sha256': compat.PATCHED_V6_HASH}
            path.write_text(json.dumps(legacy), encoding='utf-8')
            # The native trace reader changes inference inputs. It cannot use
            # the historical exception for the transport-only implementation.
            with self.assertRaisesRegex(ValueError, 'NEW output directory'):
                engine.main_from_args(args)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), legacy)
            self.assertFalse((output / 'resume_transport_patch.json').exists())
            compat.upgrade_transport_manifest(path, legacy, transport_only)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), transport_only)
            audit = json.loads((output / 'resume_transport_patch.json').read_text(encoding='utf-8'))
            self.assertEqual(audit['previous_manifest'], legacy)
            self.assertFalse(audit['prompts_or_model_settings_changed'])
            for changed in ({**legacy, 'max_questions': 2}, {**legacy, 'implementation_sha256': 'unrecognized'}):
                with self.assertRaisesRegex(ValueError, 'NEW output directory'):
                    compat.upgrade_transport_manifest(path, changed, transport_only)
                self.assertEqual(json.loads(path.read_text(encoding='utf-8')), transport_only)


if __name__ == '__main__':
    unittest.main()
