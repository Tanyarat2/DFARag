"""Shared stage probes preserve multi-label coverage, budgets and blind routing."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import stage_adaptive as adaptive, evidence_guided as b2
from Question_generation.B2.viewer_attribution import related_probes
from Question_generation.B2.stage_summary import render_stage_summary
from Question_generation.B2.build_viewer import render_report
from .test_b2_type_coverage import prepared_types, quotes


def original_case():
    case = prepared_types()
    case['original_retrieved_candidates'] = copy.deepcopy(case['saved_experiment']['retrieved'])
    case['generation_context'] = copy.deepcopy(case['saved_experiment']['selected'])
    case['trace_status']['retrieved_candidates'] = 'complete: original candidate pool'
    case['indexed_chunks'] = [{'chunk_id': 'indexed_1', 'text': 'Revenue is 10. Costs are 6.'}]
    case['stage_audit']['original']['selection'] = 'available'
    return case


class Runner:
    model_settings = {'question_generation': {'model': 'test'}, 'record_verification': {'model': 'judge'}}
    answer_model = 'test'

    def __init__(self, *, deepen=(), always_deepen=False, fail_role=None, invalid_answer_stage=None,
                 reject_stage=None, judge_result=None):
        self.calls, self.screen_counts = [], {}
        self.deepen = set(deepen)
        self.always_deepen, self.fail_role = always_deepen, fail_role
        self.invalid_answer_stage, self.reject_stage = invalid_answer_stage, reject_stage
        self.judge_result = judge_result

    def call_json(self, role, prompt, payload, validator):
        self.calls.append((role, copy.deepcopy(payload)))
        stage = payload['stage']
        if role == self.fail_role:
            self.fail_role = None
            raise RuntimeError('temporary service outage')
        if role == 'question_generation':
            if payload['strategy'] == 'static':
                assert payload['previous_diagnostic_observations'] == [] and payload['remaining_checks'] == []
            assert 'SECRET' not in json.dumps(payload)
            value = {'codes': payload['requested_codes'], 'purpose': 'Trace the requested facts through this stage.',
                'question': f'For {stage}, {payload["question_kind"]} comparison {len(self.calls)}: which requested facts have supporting evidence?',
                'anchor': {'source': 'question', 'quote': 'What are revenue and costs?'}}
        elif role == 'question_review':
            value = {'accepted': stage != self.reject_stage, 'reason': 'Specific neutral evidence comparison.',
                     'factual_target': 'The requested revenue and costs.'}
        elif role == 'record_answer':
            assert 'strategy' not in payload and 'previous_diagnostic_observations' not in payload
            if stage == self.invalid_answer_stage:
                raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Invalid citation'}])
            value = {'answer': 'The evidence table distinguishes the requested facts, source support and gaps.',
                     'abstained': False, 'evidence': quotes(payload)}
        elif role == 'diagnostic_screen':
            count = self.screen_counts.get(stage, 0)
            self.screen_counts[stage] = count + 1
            checks = []
            for code in payload['codes']:
                unavailable = code in payload['unavailable_checks']
                need = not unavailable and (self.always_deepen or code in self.deepen and count == 0)
                checks.append({'code': code, 'status': 'unavailable' if unavailable else 'needs_followup' if need else 'resolved',
                    'basis': 'missing_records' if unavailable else 'unresolved' if need else 'comparison',
                    'reason': payload['unavailable_checks'].get(code, 'The relevant scoped comparison has been inspected.'),
                    'next_check': 'Check whether the same requested cost fact remains supported.' if need else '',
                    'evidence': [] if unavailable else quotes(payload)})
            value = {'checks': checks}
        else:
            assert role == 'record_verification'
            assert 'strategy' not in payload and 'previous_diagnostic_observations' not in payload
            value = {'assessments': []}
            for code in payload['evaluation_codes']:
                result = self.judge_result or ('supported' if code in {'E4', 'E5', 'E7', 'E8', 'E10'} else 'not_supported')
                finding = {'kind': 'failure_type_check', 'code': code, 'result': result,
                           'reason': 'SECRET EVALUATOR FINDING'}
                if code == 'E9':
                    finding['answerability_basis'] = 'not_established'
                value['assessments'].append({'code': code,
                    'probe_ids': [p['probe_id'] for p in payload['diagnostic_probes'] if code in p['check_codes']],
                    'review': {'status': 'supported', 'reason': 'SECRET EVALUATOR REVIEW',
                               'evidence': quotes(payload), 'finding': finding}})
        validator(value)
        return value


class StageAdaptiveTests(unittest.TestCase):
    def run_interview(self, runner, case=None, **kwargs):
        with tempfile.TemporaryDirectory() as temp:
            return adaptive.run_case(case or prepared_types(), runner, temp, **kwargs)

    def test_three_base_questions_cover_every_available_mechanism_without_excluding_cofailures(self):
        runner = Runner()
        record = self.run_interview(runner)
        self.assertEqual(len(record['turns']), 3)
        self.assertEqual([t['stage'] for t in record['turns']], list(adaptive.STAGES))
        self.assertEqual(record['turns'][0]['check_codes'], ['E4', 'E5', 'E6'])
        self.assertTrue({'E5', 'E7', 'E8', 'E10'} <= set(record['final_attribution']['supported_failures']))
        self.assertEqual(record['failure_type_coverage']['E4']['result'], 'unknown')
        self.assertEqual(record['failure_type_coverage']['E11']['result'], 'unknown')
        self.assertTrue(all(e['result'] != 'pending' for e in record['failure_type_coverage'].values()))
        self.assertEqual(related_probes(record, 'E7')[0], (2, 'type-specific evidence review'))
        html = render_stage_summary(record, 'case-1')
        self.assertIn('Why did questioning stop in each stage?', html)
        self.assertIn('E4-E16 coverage', html)

    def test_depth_targets_only_unresolved_checks_and_preserves_every_stage(self):
        record = self.run_interview(Runner(deepen={'E6', 'E13'}))
        self.assertEqual(len(record['turns']), 5)
        self.assertEqual([t['check_codes'] for t in record['turns'] if t['question_kind'] == 'followup'], [['E6'], ['E13']])
        self.assertEqual({t['stage'] for t in record['turns']}, set(adaptive.STAGES))
        self.assertEqual(len(record['failure_type_coverage']['E13']['probe_ids']), 2)

    def test_budget_is_a_cap_and_cannot_starve_later_base_questions(self):
        record = self.run_interview(Runner(always_deepen=True), budget=3)
        self.assertEqual(len(record['turns']), 3)
        self.assertTrue(all(p['stop_reason'] == 'question_allocation_reached' for p in record['stage_progress'].values()))
        runner = Runner()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'at least 3'):
                adaptive.run_case(prepared_types(), runner, temp, budget=2)
        self.assertEqual(runner.calls, [])

    def test_e4_and_e5_can_both_be_supported_without_skipping_e7_and_e8(self):
        record = self.run_interview(Runner(), original_case())
        self.assertTrue({'E4', 'E5', 'E7', 'E8'} <= set(record['final_attribution']['supported_failures']))
        self.assertTrue(all(record['failure_type_coverage'][c]['execution'] == 'original_saved_records'
                            for c in ['E4', 'E5', 'E7', 'E8']))

    def test_gold_and_evaluator_verdict_changes_cannot_change_interview_or_stopping(self):
        inputs = []
        for suffix, result in [('A', 'not_supported'), ('B', 'unknown')]:
            case = prepared_types()
            case['reference_answer'] = 'SECRET GOLD ANSWER ' + suffix
            for doc in case['reference_documents']:
                doc['text'] = 'SECRET GOLD DOCUMENT ' + suffix
            case['reference_answerability'] = 'ANSWERABLE' if suffix == 'A' else 'UNANSWERABLE'
            runner = Runner(deepen={'E6'}, judge_result=result)
            self.run_interview(runner, case)
            blind = [(role, p) for role, p in runner.calls if role != 'record_verification']
            self.assertNotIn('SECRET', json.dumps(blind))
            self.assertNotIn('reference_answerability', json.dumps(blind))
            roles = [role for role, _ in runner.calls]
            self.assertGreater(roles.index('record_verification'), max(i for i, r in enumerate(roles) if r != 'record_verification'))
            self.assertIn('SECRET GOLD ANSWER ' + suffix, json.dumps(runner.calls))
            inputs.append(blind)
        self.assertEqual(inputs[0], inputs[1])

    def test_static_questions_and_reviews_are_locked_before_any_answers(self):
        runner = Runner()
        record = self.run_interview(runner, strategy='static')
        roles = [r for r, _ in runner.calls]
        self.assertEqual(len(record['turns']), 6)
        self.assertLess(max(i for i, r in enumerate(roles) if r in {'question_generation', 'question_review'}), roles.index('record_answer'))
        runner = Runner(reject_stage='Retrieval')
        self.run_interview(runner, strategy='static')
        roles = [r for r, _ in runner.calls]
        self.assertLess(max(i for i, r in enumerate(roles) if r in {'question_generation', 'question_review'}), roles.index('record_answer'))

    def test_resume_after_screen_or_judge_outage_does_not_reanswer_saved_probes(self):
        for role in ('diagnostic_screen', 'record_verification'):
            runner = Runner(fail_role=role)
            with tempfile.TemporaryDirectory() as temp:
                with self.assertRaisesRegex(RuntimeError, 'service outage'):
                    adaptive.run_case(prepared_types(), runner, temp)
                saved = json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))
                self.assertGreater(len(saved['turns']), 0)
                record = adaptive.run_case(prepared_types(), runner, temp)
                self.assertEqual(sum(r == 'record_answer' for r, _ in runner.calls), 3)
                count = len(runner.calls)
                adaptive.run_case(prepared_types(), runner, temp)
                self.assertEqual(count, len(runner.calls))
                self.assertEqual(record['status'], 'complete')

    def test_invalid_answer_leaves_only_that_stage_unknown(self):
        record = self.run_interview(Runner(invalid_answer_stage='Retrieval'))
        self.assertEqual(record['failure_type_coverage']['E5']['result'], 'unknown')
        self.assertEqual(record['failure_type_coverage']['E7']['result'], 'supported')
        self.assertTrue(record['diagnostics_partial'])

    def test_missing_original_logs_do_not_get_replaced_when_experiments_are_disabled(self):
        case = prepared_types()
        case.pop('saved_experiment')
        record = self.run_interview(Runner(), case)
        self.assertEqual([t['stage'] for t in record['turns']], ['Generation'])
        self.assertTrue(all(record['failure_type_coverage'][c]['result'] == 'unknown' for c in ['E4', 'E5', 'E6', 'E7', 'E8']))

    def test_batch_verification_repair_contract_keeps_the_batch_schema(self):
        payload = adaptive.stage_pack(prepared_types(), 'Retrieval', references=True)
        payload.update(evaluation_codes=['E5', 'E6'], diagnostic_probes=[{'evidence': quotes(payload)}])
        contract = b2.verification_repair_contract(payload)
        self.assertIn('assessments array', contract['response_shape'])
        self.assertTrue(contract['candidate_citations_to_check'])

    def test_full_viewer_and_aggregate_recovery_preserve_multi_code_questions(self):
        case = prepared_types()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record = adaptive.run_case(case, Runner(), root / 'cases' / 'case_001')
            b2.collect_results(root, [case], 'dynamic', 6)
            # Missing checkpoint must not silently shrink a newly versioned run.
            (root / 'cases' / 'case_001' / 'record.json').unlink()
            self.assertEqual(len(b2.collect_results(root, [case], 'dynamic', 6)), 1)
            html = render_report([{'conversation_id': case['conversation_id'], 'answer_mode': adaptive.MODE,
                                    'failed_turns': [record]}], {}, 'Raptor.json')
            self.assertIn('Investigating E4, E5, E6', html)
            self.assertIn('Stage-adaptive E4-E16', html)
            self.assertIn('Gold-blind interview', html)
            self.assertIn('E7, E8', html)
            self.assertNotIn('Read: question + retrieved passages + gold docs', html)


if __name__ == '__main__':
    unittest.main()
