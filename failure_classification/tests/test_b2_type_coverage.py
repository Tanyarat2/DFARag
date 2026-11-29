"""All type checks use their proper evidence packs, no human results, and matched static/dynamic conditions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from Question_generation.B2 import type_coverage as coverage, evidence_guided as b2
from Question_generation.B2.type_checks import CODES, prepare_coverage, evidence_pack, initial_coverage
from Question_generation.B2.stage_summary import stage_rows, render_stage_summary
from Question_generation.B2.viewer_attribution import related_probes
from .test_b2_stage_evidence import row_with_experiment, prepared_stage


def prepared_types():
    row = json.loads(json.dumps(row_with_experiment()))
    row['answerability'] = 'ANSWERABLE'
    # Needed cost evidence is retrieved but selected passages retain revenue only.
    for collection in [row['retrieval_experiment']['record']['candidates'],
                       row['reranking_experiment']['record']['selected_passages']]:
        for passage in collection:
            if passage['id'] == 'r3':
                passage['text'] = 'Revenue is 10.'
    return prepare_coverage(prepared_stage(row), row)


def quotes(payload):
    return [{'chunk_id': next(p['chunk_id'] for p in payload['scoped_records'] if p['source'] == source),
             'quote': next(p['text'] for p in payload['scoped_records'] if p['source'] == source)}
            for source in payload['required_evidence_sources']]


class Runner:
    model_settings = {'question_generation': {'model': 'test'}, 'question_review': {'model': 'test'}}
    answer_model = 'test'

    def __init__(self, fail_verify=False, fail_answer_code=None):
        self.calls = []
        self.fail_verify = fail_verify
        self.fail_answer_code = fail_answer_code

    def call_json(self, role, prompt, payload, validator):
        self.calls.append((role, copy.deepcopy(payload)))
        code = payload['code']
        if role == 'question_generation':
            if payload['strategy'] == 'static':
                assert payload['previous_diagnostic_observations'] == []
            if payload['strategy'] == 'dynamic' and code == 'E5':
                assert payload['previous_diagnostic_observations'][0]['check_code'] == 'E4'
            value = {'code': code, 'question': f'Does the supplied evidence establish or rule out {payload["rubric"]["name"]} for this request?',
                     'purpose': 'Inspect the specified mechanism without assuming it occurred.',
                     'anchor': {'source': 'question', 'quote': 'What are revenue and costs?'}}
        elif role == 'question_review':
            value = {'accepted': True, 'reason': 'Neutral check of an available evidence pack.',
                     'factual_target': 'Revenue and costs requested by the user.'}
        elif role == 'record_answer':
            assert 'previous_verified_probes' not in payload and 'previous_questions' not in payload
            assert 'strategy' not in payload  # Matched evidence access; condition-blind answerer/judge.
            if code == self.fail_answer_code:
                raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Invalid citation'}])
            value = {'answer': 'The saved pool provides the requested comparison evidence.', 'abstained': False, 'evidence': quotes(payload)}
        else:
            assert role == 'record_verification'
            assert 'previous_verified_probes' not in payload and 'strategy' not in payload
            if self.fail_verify:
                self.fail_verify = False
                raise RuntimeError('temporary verifier outage')
            value = {'status': 'supported', 'reason': 'The observation is grounded in the quoted stage records.',
                     'evidence': quotes(payload), 'finding': {'kind': 'failure_type_check', 'code': code,
                     'result': 'supported' if code == 'E7' else 'not_supported',
                     'reason': 'Useful cost evidence was retrieved but omitted from this later selected list.' if code == 'E7'
                               else 'This supplied comparison does not establish the checked mechanism.'}}
            if code == 'E9':
                value['finding']['answerability_basis'] = 'not_established'
        validator(value)
        return value


class TypeCoverageTests(unittest.TestCase):
    def test_packs_match_user_workflow_and_do_not_mix_original_with_later_selection(self):
        case = prepared_types()
        retrieval, reranking, generation = [evidence_pack(case, code) for code in ['E4', 'E7', 'E10']]
        self.assertEqual(set(p['source'] for p in retrieval['scoped_records']),
                         {'original_question', 'retrieved_candidates', 'reference_documents'})
        self.assertEqual(set(p['source'] for p in reranking['scoped_records']),
                         {'original_question', 'retrieved_candidates', 'selected_context', 'reference_documents'})
        self.assertEqual(set(p['source'] for p in generation['scoped_records']),
                         {'original_question', 'original_answer', 'selected_context', 'reference_answer'})
        self.assertEqual(retrieval['execution'], reranking['execution'])
        self.assertNotEqual(retrieval['execution'], generation['execution'])
        self.assertEqual(generation['execution'], 'original_saved_records')
        selected_ids = {p['original_chunk_id'] for p in reranking['scoped_records'] if p['source'] == 'selected_context'}
        self.assertNotIn('p', selected_ids)  # 'p' is original context; never silently substituted into the later pair.

    def test_human_labels_and_judge_reasoning_are_not_imported(self):
        raw = json.dumps(prepared_types())
        for secret in ['SECRET ANNOTATOR', 'SECRET LABEL', 'JUDGE REASON', 'HIDDEN']:
            self.assertNotIn(secret, raw)
        self.assertIn('SECRET REFERENCE ANSWER', raw)  # Gold is deliberately evaluator-accessible.

    def test_every_type_is_recorded_and_missing_chunk_or_knowledge_origin_is_unknown(self):
        ledger = initial_coverage(prepared_types())
        self.assertEqual(set(ledger), set(CODES))
        self.assertEqual([c for c in CODES if ledger[c]['result'] == 'unknown'], ['E1', 'E2', 'E3', 'E11'])
        self.assertEqual(sum(e['result'] == 'pending' for e in ledger.values()), 12)

    def test_all_testable_types_are_asked_and_static_questions_lock_before_answers(self):
        for strategy in ('dynamic', 'static'):
            runner = Runner()
            with tempfile.TemporaryDirectory() as temp:
                record = coverage.run_case(prepared_types(), runner, temp, strategy=strategy, budget=16)
                before = len(runner.calls)
                coverage.run_case(prepared_types(), runner, temp, strategy=strategy, budget=16)
                self.assertEqual(len(runner.calls), before)
            self.assertEqual(len(record['turns']), 12)
            self.assertEqual(set(t['check_code'] for t in record['turns']), set(CODES) - {'E1', 'E2', 'E3', 'E11'})
            self.assertTrue(all(v['result'] != 'pending' for v in record['failure_type_coverage'].values()))
            self.assertEqual(record['failure_type_coverage']['E7']['result'], 'supported')
            self.assertTrue(record['failure_type_coverage']['E7']['provisional'])
            self.assertIsNone(record['final_attribution']['primary_failure'])
            self.assertTrue(record['final_attribution']['label_scopes']['E7'].startswith('saved-experiment:'))
            if strategy == 'static':
                roles = [role for role, _ in runner.calls]
                self.assertLess(max(i for i, role in enumerate(roles) if role in {'question_generation', 'question_review'}),
                                roles.index('record_answer'))
            rows = stage_rows(record)
            self.assertEqual(rows[2]['labels'], ['E7'])
            self.assertIn('provisional', rows[2]['experiment_note'])
            self.assertIn('Coverage of all 16 failure types', render_stage_summary(record, 'result-1'))
            self.assertIn((record['turns'].index(next(t for t in record['turns'] if t['check_code'] == 'E7')) + 1,
                           'type-specific evidence review'), related_probes(record, 'E7'))

    def test_six_question_budget_is_rejected_before_any_model_call(self):
        runner = Runner()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'at least 12'):
                coverage.run_case(prepared_types(), runner, temp, budget=6)
        self.assertEqual(runner.calls, [])

    def test_answerable_reference_does_not_become_e9_from_missing_selected_support(self):
        payload = {**evidence_pack(prepared_types(), 'E9'), 'coverage_protocol': 'all_types_v1'}
        answer = {'answer': 'Unsupported requested aspect.', 'abstained': False, 'evidence': quotes(payload)}
        value = {'status': 'supported', 'reason': 'The scoped observation is supported.', 'evidence': quotes(payload),
                 'finding': {'kind': 'failure_type_check', 'code': 'E9', 'result': 'supported',
                             'answerability_basis': 'corpus_unanswerable', 'reason': 'Selected context lacks support.'}}
        with self.assertRaisesRegex(ValueError, 'reference task is answerable'):
            coverage.validate_review(value, answer, payload)
        value['finding']['result'] = 'not_supported'
        coverage.validate_review(value, answer, payload)

    def test_reference_gap_without_index_membership_does_not_establish_e4(self):
        payload = {**evidence_pack(prepared_types(), 'E4'), 'coverage_protocol': 'all_types_v1'}
        answer = {'answer': 'Reference gap observed.', 'abstained': False, 'evidence': quotes(payload)}
        value = {'status': 'supported', 'reason': 'Reference gap.', 'evidence': quotes(payload),
                 'finding': {'kind': 'failure_type_check', 'code': 'E4', 'result': 'supported', 'reason': 'Gold passage ID missing.'}}
        with self.assertRaisesRegex(ValueError, 'Indexed availability is unverified'):
            coverage.validate_review(value, answer, payload)

    def test_gold_alone_cannot_replace_selected_evidence_or_accept_unverified_findings(self):
        payload = {**evidence_pack(prepared_types(), 'E10'), 'coverage_protocol': 'all_types_v1'}
        citations = quotes(payload)
        answer = {'answer': 'An evidence comparison.', 'abstained': False, 'evidence': citations}
        coverage.validate_response(answer, payload)
        with self.assertRaises(ValueError):
            coverage.validate_response(dict(answer, evidence=[c for c in citations if c['chunk_id'].startswith('reference_answer:')]), payload)
        value = {'status': 'uncertain', 'reason': 'The finding is unverified.', 'evidence': [],
                 'finding': {'kind': 'failure_type_check', 'code': 'E10', 'result': 'supported', 'reason': 'Unverified.'}}
        with self.assertRaisesRegex(ValueError, 'unverified/abstained'):
            coverage.validate_review(value, answer, payload)

    def test_e9_ambiguity_is_distinct_from_corpus_answerability_and_needs_explicit_basis(self):
        case = prepared_types()
        case['question'] = 'What about it?'
        payload = {**evidence_pack(case, 'E9'), 'coverage_protocol': 'all_types_v1'}
        answer = {'answer': 'The pronoun has no referent in the supplied empty history.', 'abstained': False, 'evidence': quotes(payload)}
        value = {'status': 'supported', 'reason': answer['answer'], 'evidence': quotes(payload),
                 'finding': {'kind': 'failure_type_check', 'code': 'E9', 'result': 'supported',
                             'answerability_basis': 'unclear_request', 'reason': answer['answer']}}
        coverage.validate_review(value, answer, payload)

    def test_invalid_answers_stay_unknown_and_api_failures_resume_without_reanswering(self):
        runner = Runner(fail_answer_code='E5')
        with tempfile.TemporaryDirectory() as temp:
            record = coverage.run_case(prepared_types(), runner, temp, budget=16)
            self.assertEqual(record['failure_type_coverage']['E5']['result'], 'unknown')
            self.assertTrue(record['diagnostics_partial'])
            self.assertFalse(any(role == 'record_verification' and p['code'] == 'E5' for role, p in runner.calls))
        runner = Runner(fail_verify=True)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, 'temporary verifier'):
                coverage.run_case(prepared_types(), runner, temp, budget=16)
            saved = json.loads((Path(temp) / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(len(saved['turns']), 1)
            coverage.run_case(prepared_types(), runner, temp, budget=16)
            self.assertEqual(sum(role == 'record_answer' and p['code'] == 'E4' for role, p in runner.calls), 1)

    def test_classifier_model_selects_type_judge_and_unused_legacy_roles_do_not_appear(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = coverage.configure_runner(SimpleNamespace(model='generator', review_model='reviewer',
                answer_model='answerer', classifier_model='type-judge', reasoning_effort=None, output_dir=Path(temp)))
        self.assertEqual(runner.model_settings['record_verification']['model'], 'type-judge')
        self.assertEqual(runner.model_settings['record_answer']['model'], 'answerer')
        self.assertEqual(set(runner.model_settings), {'question_generation', 'question_review', 'record_answer', 'record_verification'})


if __name__ == '__main__':
    unittest.main()
