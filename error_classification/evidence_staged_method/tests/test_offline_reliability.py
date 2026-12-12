"""Regression fixtures use saved responses and synthetic evidence; networking stays disabled."""
import copy
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..api.spending import SpendingError, SpendingGuard, validate_allowance
from ..data.multiturn import build_mtrag_case_input
from ..evidence.answer_provenance import (map_answer_sources, normalize_answer_sources, answer_tokens,
                                         generator_passages)
from ..evidence.conversation_scope import normalize_resolution, resolve_information_need
from ..evidence.fact_map import catalog
from ..evidence.generation_claims import findings_from_claims
from ..reporting.multiturn import finalize_detection, detection_view
from ..run_multiturn import main
from .test_history_evidence import record, facts, trace, FACT
from tests.test_multiturn_classification import row, CASH
from tests import test_mtrag_reliability as previous

ROOT = Path(__file__).resolve().parents[3]


class Replies:
    model = 'offline-reliability'

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def ask_json(self, **request):
        self.requests.append(copy.deepcopy(request))
        return {'parsed': copy.deepcopy(next(self.outputs))}


def resolution(need, *, refs=None, status='resolved'):
    return dict(status=status, information_need=need,
        evidence=[{'history_ref': r} for r in refs or []], constraints=[], corrections=[],
        ambiguity_basis=None, unresolved_terms=[], reason='Actual conversational binding.',
        uncertainty=None if status == 'resolved' else 'Competing meanings remain.')


def unknown_claim(case, ident, quote):
    return dict(claim_id=ident, claim=quote, answer_quote=quote, occurrence=0, source_status='unknown',
        source_matches=[], contradicting_matches=[], inspected_refs=list(catalog(case, 'GH')),
        reason='Only assertion extraction is tested; factual provenance remains unknown.')


class OfflineReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.network = patch.object(socket.socket, 'connect', side_effect=AssertionError('Offline tests forbid network'))
        self.network.start(); self.addCleanup(self.network.stop)

    def test_selectors_restore_exact_user_quotes(self):
        c = build_mtrag_case_input(row())
        raw = resolution('Acme cash flow?', refs=['h0'])
        raw['constraints'] = [{'text': 'Keep Acme as the company.', 'history_ref': 'h0'}]
        result = normalize_resolution(raw, c)
        self.assertEqual(result['validation_errors'], [])
        self.assertEqual(result['evidence'][0]['quote'], c['conversation_history'][0]['content'])
        self.assertEqual(result['constraints'][0]['message_index'], 0)

    def test_invalid_future_selector_or_conflicting_quote_is_not_repaired_by_guessing(self):
        c = build_mtrag_case_input(row())
        for item in ({'history_ref': 'h99'}, {'history_ref': 'h0', 'quote': 'invented'},
                     {'history_ref': 'h0', 'message_index': 1}):
            raw = resolution('Acme cash flow?'); raw['evidence'] = [item]
            self.assertEqual(normalize_resolution(raw, c)['status'], 'incomplete')

    def test_assistant_can_resolve_reference_but_cannot_supply_user_constraint(self):
        c = build_mtrag_case_input(row()); raw = resolution('Acme cash flow?', refs=['h1'])
        self.assertEqual(normalize_resolution(raw, c)['evidence'][0]['role'], 'assistant')
        raw['constraints'] = [{'text': 'Assume the assistant is correct.', 'history_ref': 'h1'}]
        self.assertTrue(normalize_resolution(raw, c)['validation_errors'])
        self.assertEqual(c['generation_history'], [])

    def test_self_contained_child_safety_question_needs_no_fake_history_quote(self):
        c = build_mtrag_case_input(row())
        c['original_question'] = 'How to keep children safe during physical activity.'
        result = normalize_resolution(resolution(c['original_question']), c)
        self.assertEqual(result['status'], 'resolved'); self.assertEqual(result['evidence'], [])

    def test_optional_missing_detail_cannot_establish_ambiguity_without_alternatives(self):
        c = build_mtrag_case_input(row()); raw = resolution('Cash flow?', status='ambiguous')
        result = normalize_resolution(raw, c)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any('competing interpretations' in e for e in result['validation_errors']))

    def test_genuine_ambiguity_is_preserved(self):
        c = build_mtrag_case_input(row()); raw = resolution('Which company?', refs=['h0'], status='ambiguous')
        raw['ambiguity_basis'] = dict(alternatives=['Company A cash flow', 'Company B cash flow'],
                                      material_difference='The intended company changes the requested fact.')
        self.assertEqual(normalize_resolution(raw, c)['status'], 'ambiguous')

    def test_bounded_resolution_repair_uses_catalog(self):
        c = build_mtrag_case_input(row()); runner = Replies([resolution('Cash flow?', refs=['h99']),
                                                           resolution('Acme cash flow?', refs=['h0'])])
        result, audit = resolve_information_need(runner, c, 2)
        self.assertEqual(result['status'], 'resolved'); self.assertEqual(len(audit), 2)
        self.assertIn('history_spans', runner.requests[0]['prompt'])
        self.assertIn('Carry forward explicit user settings', runner.requests[0]['prompt'])

    def test_c_tschudii_inherited_wild_scope_selector_fixture(self):
        data = ROOT / 'dataset/Failure_data/Vector.json'
        c = build_mtrag_case_input(json.loads(data.read_text())[0])
        raw = resolution('Whether c. tschudii has predators in the wild.', refs=['h0', 'h4'])
        raw['constraints'] = [{'text': 'Retain the wild setting.', 'history_ref': 'h0'}]
        raw['corrections'] = [{'text': 'Use c. tschudii rather than domesticated guinea pigs.', 'history_ref': 'h4'}]
        result = normalize_resolution(raw, c)
        self.assertEqual(result['status'], 'resolved')
        self.assertIn('in the wild', result['constraints'][0]['quote'])

    def test_e12_cannot_be_entirely_unanswered(self):
        c = build_mtrag_case_input(record(grounding='supported'))
        nomination = dict(fact_id='revenue', reason='The amount was omitted.', essentiality='explicit_request',
                          essential_reason='Required by the request.', request_quote=c['original_question'],
                          request_message_index=None)
        found, errors, _, _ = findings_from_claims(dict(claims=[], omissions=[nomination]), c, facts(), trace(c))
        self.assertFalse(found); self.assertTrue(any('correctly answered part' in e for e in errors))

    def test_e12_optional_or_gold_only_nomination_rejected(self):
        c = build_mtrag_case_input(record(grounding='supported'))
        answered = dict(answer_quote=c['original_rag_answer'], relation='supported', fact_ids=['revenue'],
                        question_relation='answers_request', source_matches=[dict(ref='G:cash', quote=CASH)],
                        reason='Separate answered part fixture.')
        nomination = dict(fact_id='revenue', reason='Requested amount omitted.', essentiality='optional_background',
                          essential_reason='Mentioned only in reference.', request_quote='Only in gold',
                          request_message_index=None)
        found, errors, _, _ = findings_from_claims(dict(claims=[answered], omissions=[nomination]), c, facts(), trace(c))
        self.assertFalse(any(f['code'] == 'E12' for f in found))
        self.assertTrue(any('optional' in e for e in errors)); self.assertTrue(any('request anchor' in e for e in errors))

    def test_source_map_targets_missing_number_and_preserves_frozen_claims(self):
        r = row(); r.pop('conversation'); r['answer'] = 'The first value is 10. The final value is 18.'
        c = build_mtrag_case_input(r)
        first = dict(claims=[unknown_claim(c, 'a', 'The first value is 10.')], reason='Partial extraction.')
        second = dict(claims=[unknown_claim(c, 'b', 'The final value is 18.')], reason='Fill gap only.')
        runner = Replies([first, second]); result, audit = map_answer_sources(runner, c, 2)
        frozen = normalize_answer_sources(first, c)['claims'][0]
        self.assertEqual(result['validation_errors'], []); self.assertEqual(len(audit), 2)
        self.assertEqual(result['claims'][0], frozen)
        self.assertEqual(result['source_map_repair']['frozen_claim_ids'], ['a'])
        self.assertIn('The final value is 18.', runner.requests[1]['prompt'])
        self.assertTrue(result['source_map_repair']['valid_claims_preserved'])

    def test_source_repair_cannot_overwrite_valid_assertion(self):
        r = row(); r.pop('conversation'); r['answer'] = 'Value 10. Value 18.'; c = build_mtrag_case_input(r)
        first = dict(claims=[unknown_claim(c, 'a', 'Value 10.')], reason='Partial')
        runner = Replies([first, dict(claims=[unknown_claim(c, 'a', 'Value 18.')], reason='Overwrite')])
        result, audit = map_answer_sources(runner, c, 2)
        self.assertEqual(result['claims'][0]['answer_quote'], 'Value 10.')
        self.assertTrue(any('frozen valid claim' in e for e in result['validation_errors']))
        self.assertEqual(len(audit), 2)

    def test_empty_numeric_map_is_not_complete(self):
        r = row(); r.pop('conversation'); r['answer'] = 'Protection lasts until age 18.'
        c = build_mtrag_case_input(r)
        result = normalize_answer_sources({'claims': [], 'reason': 'Omitted'}, c)
        self.assertEqual(result['status'], 'needs_review'); self.assertTrue(result['coverage_gaps'])

    def test_invalid_source_claim_does_not_mask_numeric_coverage(self):
        r = row(); r.pop('conversation'); r['answer'] = 'The value is 18.'; c = build_mtrag_case_input(r)
        claim = unknown_claim(c, 'invalid', r['answer'])
        claim.update(source_status='matched', source_matches=[dict(ref='G:invented', quote='invented')])
        result = normalize_answer_sources({'claims': [claim], 'reason': 'Invalid source'}, c)
        self.assertTrue(any(g['marker'] == '18' for g in result['coverage_gaps']))

    def test_empty_map_cannot_hide_negative_source_availability_assertion(self):
        r = row(); r.pop('conversation'); r['answer'] = 'No information is provided.'
        result = normalize_answer_sources({'claims': [], 'reason': 'Missing'}, build_mtrag_case_input(r))
        self.assertEqual(result['status'], 'needs_review')
        self.assertEqual(result['coverage_gaps'][0]['marker'], 'No')

    def test_source_mapping_has_only_one_repair_pass(self):
        r = row(); r.pop('conversation'); r['answer'] = 'The value is 18.'; c = build_mtrag_case_input(r)
        runner = Replies([{'claims': [], 'reason': 'Missing'}, {'claims': [], 'reason': 'Still missing'}])
        result, audit = map_answer_sources(runner, c, 2)
        self.assertEqual(len(audit), 2); self.assertEqual(result['status'], 'needs_review')

    def test_recorded_age18_clarification_is_excluded_without_repair(self):
        old = ROOT / 'result/error_classification/mtrag_cost_validation10_JEV_20261124_01/run'
        qid = 'Vector:0ef145e49938dfb9b6eefe781d21dca8#3'
        record_result = json.loads((old / 'predictions_by_query.json').read_text())[qid]
        r = next(r for r in json.loads((ROOT / 'dataset/Failure_data/Vector.json').read_text()) if r['case_id'] == qid)
        sidecar = ROOT / 'error_classification/evidence_staged_method/pilots/history_vector10_20261124/history_evidence.json'
        r.update(json.loads(sidecar.read_text())['cases'][qid])
        c = build_mtrag_case_input(r); source = record_result['answer_source_map']
        initial = dict(claims=source['claims'], reason=source['reason'])
        before = normalize_answer_sources(initial, c)
        self.assertFalse(before['validation_errors'])
        quote = 'If you need specific guidance on protecting an 18-year-old, please provide more context.'
        runner = Replies([initial])
        result, audit = map_answer_sources(runner, c, 2)
        self.assertFalse(result['validation_errors'])
        self.assertEqual(len(audit), 1)
        self.assertEqual([c['answer_quote'] for c in result['claims']], [c['answer_quote'] for c in source['claims']])
        self.assertEqual(result['excluded_clarifications'][0]['quote'], quote)

    def test_reporting_counts_context_failure_separately_from_clean_generation(self):
        result = dict(supported_failures=['E10'], all_supported_failures=['E10'], pipeline_failures=[],
            stage_validation_errors={}, conversation_resolution=dict(status='incomplete', validation_errors=['Bad quote']))
        finalize_detection(result)
        self.assertTrue(result['final_detection']['generation_format_valid'])
        self.assertFalse(result['final_detection']['technical_assessment_complete'])
        self.assertEqual(result['final_detection']['technical_errors']['conversation_resolution'], ['Bad quote'])
        self.assertEqual(detection_view(result)['stage_validation_errors']['conversation_resolution'], ['Bad quote'])

    def test_context_unknown_is_not_reported_as_fully_complete(self):
        result = dict(supported_failures=['E10'], all_supported_failures=['E10'], stage_validation_errors={},
                      conversation_resolution=dict(status='ambiguous', validation_errors=[]))
        finalize_detection(result)
        self.assertFalse(result['final_detection']['technical_assessment_complete'])
        self.assertEqual(result['final_detection']['status'], 'supported_findings_with_unresolved_checks')

    def test_expected_missing_parent_documents_are_separate_from_technical_errors(self):
        result = dict(supported_failures=[], all_supported_failures=[], stage_validation_errors={},
            conversation_resolution=dict(status='resolved', validation_errors=[]),
            assessment_availability={'chunking': 'not_assessable_reference_passages_only'})
        finalize_detection(result)
        self.assertTrue(result['final_detection']['technical_validation_passed'])
        self.assertTrue(result['final_detection']['technical_assessment_complete'])
        self.assertIn('chunking', result['final_detection']['unavailable_assessments'])

    def test_review_packets_are_blinded_and_keep_target_history_boundaries(self):
        from ..review.prepare_multiturn_review import prepare
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); r = row(); r['answer'] = 'ORIGINAL_TARGET_ANSWER'
            r.pop('conversation'); r['failure_types'] = ['HIDDEN_PRIOR_PREDICTION']; r['judge_evaluation'] = {'reason': 'HIDDEN_MACHINE_JUDGE'}
            (p / 'input.json').write_text(json.dumps([r]))
            prepare(p / 'input.json', p / 'review', [r['case_id']])
            packets = json.loads((p / 'review/blinded_packets.json').read_text())
            self.assertNotIn('HIDDEN', json.dumps(packets))
            self.assertEqual(packets[0]['input']['original_rag_answer'], r['answer'])
            self.assertEqual(packets[0]['input']['conversation_history'], r['history'])
            self.assertTrue(all(c['status'] is None for c in packets[0]['annotation']['checks'].values()))

    def test_allowance_must_cover_declared_budget_not_only_be_positive(self):
        with self.assertRaises(SpendingError): validate_allowance({'limit': 50, 'limit_remaining': 0.01}, 0.1)
        self.assertEqual(validate_allowance({'limit': 50, 'limit_remaining': 1}, 0.1)['status'], 'passed')

    def test_allowance_invalid_unknown_and_zero_values_fail_conservatively(self):
        for data, budget in [({'limit': 50}, 1), ({'limit_remaining': 0}, 1), ({'limit_remaining': -1}, 1),
                             ({'limit_remaining': 1}, float('nan')), ({'limit_remaining': 1}, 0)]:
            with self.subTest(data=data, budget=budget), self.assertRaises(SpendingError): validate_allowance(data, budget)

    def test_guard_tracks_unique_costs_and_stops_after_budget(self):
        guard = SpendingGuard(.1); guard.observe('a', {'cost': .06}); guard.observe('a', {'cost': .06})
        guard.before_request(); guard.observe('b', {'cost': .05})
        self.assertAlmostEqual(guard.snapshot()['reported_cost_usd'], .11)
        with self.assertRaises(SpendingError): guard.before_request()

    def test_unknown_reported_cost_stops_further_paid_requests(self):
        guard = SpendingGuard(1); guard.observe('a', {'total_tokens': 100})
        with self.assertRaises(SpendingError): guard.before_request()

    def test_guard_is_enforced_before_transport_but_allows_cache_hits(self):
        with tempfile.TemporaryDirectory() as directory:
            guard = SpendingGuard(.015)
            runner = previous.CheckpointAndRecoveryTests().configure(directory, spending_guard=guard)
            request = dict(stage='staged_generation_claim_batch_test', prompt='Fixed evidence',
                           validator=lambda r: r == {'value': 1}, max_completion_tokens=6000, temperature=0)
            runner.ask_json(**request)
            self.assertTrue(runner.ask_json(**request)['cache_hit'])
            with self.assertRaises(SpendingError): runner.ask_json(**dict(request, prompt='Different evidence'))
            self.assertEqual(runner.client.chat.completions.create.call_count, 1)

    def test_cli_requires_budget_before_openrouter_model_client(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); (p / 'input.json').write_text(json.dumps([row()]))
            with patch('error_classification.evidence_staged_method.api.multiturn_runner.MultiturnRunner') as client, patch('sys.stderr', new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(['--input', str(p / 'input.json'), '--output', str(p / 'output'), '--execute',
                          '--api-base-url', 'https://openrouter.ai/api/v1'])
                client.assert_not_called()

    def test_cli_allowance_failure_stops_before_model_client(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); (p / 'input.json').write_text(json.dumps([row()]))
            with patch('error_classification.evidence_staged_method.api.spending.check_openrouter_allowance', side_effect=SpendingError('Insufficient allowance')) as check, patch('error_classification.evidence_staged_method.api.multiturn_runner.MultiturnRunner') as client:
                with self.assertRaises(SystemExit):
                    main(['--input', str(p / 'input.json'), '--output', str(p / 'output'), '--execute',
                          '--api-base-url', 'https://openrouter.ai/api/v1', '--spend-budget-usd', '1'])
                check.assert_called_once(); client.assert_not_called()
                self.assertEqual(json.loads((p / 'output/spending_preflight.json').read_text())['status'], 'stopped')


if __name__ == '__main__':
    unittest.main()
