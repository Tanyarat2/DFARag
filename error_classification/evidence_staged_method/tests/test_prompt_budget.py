"""Request-size accounting and local stops without paid calls or evidence loss."""
import contextlib
import copy
import io
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ..api.client import ClassifierRunner
from ..api.multiturn_runner import MultiturnRunner
from ..api.prompt_budget import PromptBudget, PromptBudgetExceeded
from ..api.spending import SpendingGuard
from ..configuration.config import load_settings
from ..evidence.fact_map import ask_record
from ..run_multiturn import main
from tests.test_multiturn_classification import row


def arguments(prompt='Complete history and evidence', output=100):
    return dict(model='unknown-router', messages=[dict(role='system',content='Instructions'),
        dict(role='user',content=prompt)],max_completion_tokens=output)


class PromptBudgetTests(unittest.TestCase):
    def setUp(self):
        for name,target in (('connect',socket.socket),('create_connection',socket)):
            block=patch.object(target,name,side_effect=AssertionError('Offline tests forbid network'))
            block.start();self.addCleanup(block.stop)

    def runner(self,directory,budget=None,*,multiturn=False,**kwargs):
        response=SimpleNamespace(id='offline-response',model='offline-served-model',provider='offline',
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":1}'),finish_reason='stop')],
            usage=SimpleNamespace(prompt_tokens=3,completion_tokens=2,total_tokens=5,
                model_dump=lambda:dict(prompt_tokens=3,completion_tokens=2,total_tokens=5,cost=.01)))
        with patch.dict(os.environ,{'PROMPT_TEST_KEY':'synthetic-credential'}),patch(
                'error_classification.evidence_staged_method.api.client.OpenAI') as factory:
            factory.return_value.base_url='https://example.invalid/v1'
            factory.return_value.chat.completions.create.return_value=response
            cls=MultiturnRunner if multiturn else ClassifierRunner
            return cls('typesafe/jev-router',[],[],api_base_url='https://example.invalid/v1',
                api_key_env='PROMPT_TEST_KEY',cache_path=Path(directory)/'cache.json',prompt_budget=budget,**kwargs)

    def ask(self,runner,**kwargs):
        return runner.ask_json(stage=kwargs.pop('stage','test_stage'),prompt=kwargs.pop('prompt','Actual evidence'),
            validator=lambda value:value=={'value':1},max_completion_tokens=kwargs.pop('max_completion_tokens',100),**kwargs)

    def test_bad_budget_values_rejected(self):
        for options in (dict(max_prompt_tokens=0),dict(max_prompt_tokens=True),dict(context_window_tokens=-1),
                        dict(context_window_tokens=1.5),dict(safety_margin_tokens=-1),dict(safety_margin_tokens=True)):
            with self.subTest(options=options),self.assertRaises(ValueError):PromptBudget(**options)

    def test_messages_and_schema_are_counted_without_modification(self):
        request=arguments('Question\nPrevious Q/A\nTwenty documents\nFive passages')
        request['response_format']={'type':'json_schema','json_schema':{'name':'result','schema':{
            'type':'object','properties':{'evidence':{'type':'string','description':'Exact quotation '*20}}}}}
        original=copy.deepcopy(request)
        result=PromptBudget().inspect('mapping',request)
        expected=json.dumps({'messages':request['messages'],'response_format':request['response_format']},
                            ensure_ascii=False,separators=(',',':'))
        self.assertEqual(result['estimated_input_tokens'],len(expected.encode('utf-8')))
        self.assertTrue(result['schema_included']);self.assertEqual(request,original)

    def test_unicode_bytes_are_not_mistaken_for_character_count(self):
        result=PromptBudget().inspect('history',arguments('คำถาม 中文 🐉'))
        self.assertGreater(result['input_utf8_bytes'],result['input_characters'])
        self.assertFalse(result['exact_token_count'])

    def test_total_reserves_output_and_margin(self):
        result=PromptBudget(context_window_tokens=10000,safety_margin_tokens=123).inspect('generation',arguments(output=6000))
        self.assertEqual(result['estimated_total_tokens'],result['estimated_input_tokens']+6000+123)
        self.assertEqual(result['status'],'within_configured_limits')

    def test_exact_configured_boundary_passes(self):
        request=arguments();raw=PromptBudget(safety_margin_tokens=0).inspect('stage',request)
        result=PromptBudget(max_prompt_tokens=raw['estimated_input_tokens'],
            context_window_tokens=raw['estimated_total_tokens'],safety_margin_tokens=0).inspect('stage',request)
        self.assertFalse(result['violations'])

    def test_unknown_router_capacity_is_not_guessed(self):
        result=PromptBudget().inspect('stage',arguments())
        self.assertEqual(result['status'],'limit_not_configured')
        self.assertIsNone(result['context_window_tokens'])

    def test_json_mode_overhead_is_included(self):
        request=arguments();base=PromptBudget().inspect('stage',request)
        request['response_format']={'type':'json_object'}
        result=PromptBudget().inspect('stage',request)
        self.assertGreater(result['estimated_input_tokens'],base['estimated_input_tokens'])

    def test_input_cap_blocks_before_any_api_call_or_cache_write(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(max_prompt_tokens=1))
            with self.assertRaisesRegex(PromptBudgetExceeded,'No model request sent'):
                self.ask(runner,prompt='Complete evidence must not be truncated')
            runner.client.chat.completions.create.assert_not_called()
            self.assertEqual(runner.api_calls,0);self.assertEqual(runner.cache,{})
            self.assertFalse(runner.prompt_size_checks[0]['evidence_truncated'])
            self.assertFalse(runner.prompt_size_checks[0]['model_request_sent'])

    def test_output_reservation_can_exceed_context_even_for_short_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(context_window_tokens=1000,safety_margin_tokens=0))
            with self.assertRaises(PromptBudgetExceeded):self.ask(runner,max_completion_tokens=2000)
            runner.client.chat.completions.create.assert_not_called()

    def test_allowed_request_payload_and_output_budget_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(context_window_tokens=10000))
            expected=runner.build_chat_completion_arguments('Actual evidence',100,None,json_mode=True)
            result=self.ask(runner,json_mode=True)
            self.assertEqual(result['parsed'],{'value':1})
            self.assertEqual(runner.client.chat.completions.create.call_args.kwargs,expected)
            check=runner.prompt_size_checks[0]
            self.assertEqual(check['request_hash'],result['request_hash'])
            self.assertTrue(check['model_request_sent'])

    def test_default_configuration_measures_fresh_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory);self.ask(runner)
            self.assertEqual(runner.prompt_size_checks[0]['status'],'limit_not_configured')

    def test_valid_cache_hit_needs_no_new_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory);self.ask(runner)
            runner.prompt_budget=PromptBudget(max_prompt_tokens=1)
            result=self.ask(runner)
            self.assertTrue(result['cache_hit'])
            self.assertEqual(runner.client.chat.completions.create.call_count,1)
            self.assertEqual(len(runner.prompt_size_checks),1)

    def test_text_transport_is_guarded(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(max_prompt_tokens=1))
            with self.assertRaises(PromptBudgetExceeded):
                runner.ask_text(stage='official_extraction',prompt='Original third-party prompt',max_completion_tokens=100)
            runner.client.chat.completions.create.assert_not_called()

    def test_text_transport_preserves_original_message_list(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory);messages=[dict(role='user',content='Verbatim prompt')]
            original=copy.deepcopy(messages)
            runner.ask_text(stage='official',prompt=messages,max_completion_tokens=100)
            self.assertEqual(messages,original)
            self.assertEqual(runner.client.chat.completions.create.call_args.kwargs['messages'],original)

    def test_multiturn_uses_actual_generation_output_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(context_window_tokens=6000,safety_margin_tokens=0),multiturn=True)
            with self.assertRaises(PromptBudgetExceeded):
                self.ask(runner,stage='staged_generation_claim_batch_000_v2',max_completion_tokens=7000)
            self.assertEqual(runner.prompt_size_checks[0]['reserved_output_tokens'],6000)
            runner.client.chat.completions.create.assert_not_called()

    def test_multiturn_uses_actual_coverage_output_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(context_window_tokens=6000,safety_margin_tokens=0),multiturn=True)
            result=self.ask(runner,stage='staged_generation_coverage_v2_1',max_completion_tokens=7000)
            self.assertEqual(result['parsed'],{'value':1})
            self.assertEqual(runner.prompt_size_checks[0]['reserved_output_tokens'],4000)

    def test_local_size_stop_is_not_an_unknown_api_charge(self):
        with tempfile.TemporaryDirectory() as directory:
            guard=SpendingGuard(1)
            runner=self.runner(directory,PromptBudget(max_prompt_tokens=1),multiturn=True,spending_guard=guard)
            with self.assertRaises(PromptBudgetExceeded):self.ask(runner)
            self.assertEqual(guard.snapshot()['reported_cost_usd'],0)
            self.assertEqual(guard.unknown_cost_responses,0)

    def test_oversized_stage_is_not_retried_as_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            runner=self.runner(directory,PromptBudget(max_prompt_tokens=1))
            with self.assertRaises(PromptBudgetExceeded):
                ask_record(runner,'fact_mapping','Complete evidence',lambda raw:{'validation_errors':[]},max_passes=2)
            self.assertEqual(len(runner.prompt_size_checks),1)

    def test_reports_do_not_store_evidence_or_credentials(self):
        result=PromptBudget(max_prompt_tokens=1).inspect('stage',arguments('SENSITIVE_EVIDENCE_AND_CREDENTIAL'))
        self.assertNotIn('SENSITIVE_EVIDENCE',json.dumps(result))
        self.assertNotIn('SENSITIVE_EVIDENCE',str(PromptBudgetExceeded(result)))

    def test_single_turn_yaml_accepts_explicit_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'config.yaml'
            p.write_text('error_classification:\n  input_file: input.json\n  output_dir: output\n'
                '  max_prompt_tokens: 32000\n  context_window_tokens: 128000\n  prompt_safety_margin_tokens: 2048\n')
            settings=load_settings(p)
            self.assertEqual(settings.max_prompt_tokens,32000)
            self.assertEqual(settings.context_window_tokens,128000)
            self.assertEqual(settings.prompt_safety_margin_tokens,2048)

    def test_invalid_single_turn_budget_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'config.yaml'
            p.write_text('error_classification:\n  input_file: input.json\n  output_dir: output\n  max_prompt_tokens: -1\n')
            with self.assertRaises(ValueError):load_settings(p)

    def test_multiturn_offline_manifest_records_budget_without_constructing_client(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/'input.json').write_text(json.dumps([row()]))
            with contextlib.redirect_stdout(io.StringIO()),patch(
                    'error_classification.evidence_staged_method.api.multiturn_runner.MultiturnRunner',
                    side_effect=AssertionError('No client in offline preparation')):
                main(['--input',str(p/'input.json'),'--output',str(p/'out'),
                      '--max-prompt-tokens','32000','--context-window-tokens','128000'])
            manifest=json.loads((p/'out/manifest.json').read_text())
            self.assertEqual(manifest['prompt_budget']['max_prompt_tokens'],32000)
            self.assertFalse(manifest['inference_performed'])

    def test_multiturn_bad_budget_fails_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'out'
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(['--output',str(out),'--context-window-tokens','-1'])
            self.assertFalse(out.exists())

    def test_multiturn_size_stop_is_saved_and_stops_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);first=row();second=copy.deepcopy(first)
            second['case_id']='Method:second#2';second['id']='second';second['task_id']='second-task'
            (p/'input.json').write_text(json.dumps([first,second]));seen=[]
            class MockClassifier:
                def __init__(self,runner,**kwargs):self.runner=runner
                def classify(self,case):
                    seen.append(case['case_id'])
                    self.runner.ask_json(stage='staged_fact_map_v2_0',prompt='All recorded evidence',
                        validator=lambda value:True,max_completion_tokens=7000)
                    raise AssertionError('Over-budget requests must stop')
            with patch.dict(os.environ,{'PROMPT_TEST_KEY':'synthetic-credential'}),patch(
                    'error_classification.evidence_staged_method.api.client.OpenAI') as factory,patch(
                    'error_classification.evidence_staged_method.pipeline.staged.StagedFailureClassifier',MockClassifier):
                factory.return_value.base_url='https://example.invalid/v1'
                with self.assertRaises(SystemExit):
                    main(['--input',str(p/'input.json'),'--output',str(p/'out'),'--execute',
                        '--api-base-url','https://example.invalid/v1','--api-key-env','PROMPT_TEST_KEY',
                        '--max-prompt-tokens','1'])
                factory.return_value.chat.completions.create.assert_not_called()
            self.assertEqual(seen,[first['case_id']])
            errors=json.loads((p/'out/execution_errors.json').read_text())
            self.assertEqual(errors[first['case_id']]['type'],'PromptBudgetExceeded')
            self.assertIn('No model request sent',errors[first['case_id']]['message'])
            manifest=json.loads((p/'out/manifest.json').read_text())
            self.assertFalse(manifest['inference_performed'])
            self.assertEqual(manifest['logical_model_requests_attempted'],0)
            checks=json.loads(next((p/'out/prompt_size_checks').glob('*.json')).read_text())
            self.assertEqual(checks[0]['status'],'over_limit')


if __name__=='__main__':unittest.main()
