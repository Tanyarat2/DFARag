"""Requests are not factual claims; adjacent assertions retain all grounding checks."""
import copy
import json
import socket
import unittest
from pathlib import Path
from unittest.mock import patch

from ..data.multiturn import build_mtrag_case_input
from ..evidence.answer_provenance import map_answer_sources, normalize_answer_sources
from ..evidence.clarifications import (clarification_spans, clarification_only,
    filter_findings, excluded_quote, add_finding_anchor)
from ..evidence.multiturn_prompt import compact_case
from ..evidence.history_evidence import target_fingerprint
from ..pipeline.staged import assess_generation, normalize_generation
from ..reporting.multiturn import finalize_detection, detection_view
from .test_history_evidence import record, facts, trace
from .test_offline_reliability import unknown_claim


REQUEST = 'If you need specific guidance on protecting an 18-year-old, please provide more context.'
FOLLOWUP = 'If you provide more details about the error or environment, I can offer further assistance.'
ROOT = Path(__file__).resolve().parents[3]


def saved_pilot_cases():
    directory = ROOT / 'error_classification/evidence_staged_method/pilots/history_vector10_20261124'
    ids = json.loads((directory / 'selected_case_ids.json').read_text())
    exposure = json.loads((directory / 'history_evidence.json').read_text())['cases']
    rows = {r['case_id']: r for r in json.loads((ROOT / 'dataset/Failure_data/Vector.json').read_text())}
    cases = {}
    for ident in ids:
        row = copy.deepcopy(rows[ident])
        row.update(exposure[ident])
        cases[ident] = build_mtrag_case_input(row)
    return cases


def case(answer):
    r = record()
    r['answer'] = answer
    r['generator_history_evidence']['target_fingerprint'] = target_fingerprint(r)
    c = build_mtrag_case_input(r)
    c['_classification_context'] = {'enabled': True}
    return c


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        block = patch.object(socket.socket, 'connect', side_effect=AssertionError('Offline only'))
        block.start()
        self.addCleanup(block.stop)

    def test_recorded_conditional_request_is_not_an_age_assertion(self):
        self.assertTrue(clarification_only(REQUEST, clarification_spans(REQUEST)))

    def test_recorded_select_followup_is_excluded_in_full(self):
        self.assertTrue(clarification_only(FOLLOWUP, clarification_spans(FOLLOWUP)))
        self.assertEqual(clarification_spans(FOLLOWUP)[0]['quote'], FOLLOWUP)

    def test_invitation_cannot_hide_factual_advice_or_asserted_topic(self):
        for text in (
                FOLLOWUP[:-1] + ' because LIMIT always fixes SQL errors.',
                FOLLOWUP[:-1] + ' and protection ends at 18.',
                'If you provide more details about the policy which ends at 18, I can offer further assistance.',
                'If you provide more details, the protection ends at 18.'):
            with self.subTest(text=text):
                self.assertFalse(clarification_spans(text))

    def test_only_conditional_followup_skips_generation_calls(self):
        c = case(FOLLOWUP)
        result, audit = assess_generation(None, c, facts(), trace(c), 2)
        self.assertEqual(result['generation_skipped_reason'], 'pure_clarification_request')
        self.assertFalse(result['validation_errors'])
        self.assertEqual(audit, [])

    def test_all_ten_real_targets_have_exact_expected_exclusions(self):
        expected = {
            'Vector:0ef145e49938dfb9b6eefe781d21dca8#3': [REQUEST],
            'Vector:1c041ce47a81941c26899fdf08bde961#1': [FOLLOWUP],
        }
        cases = saved_pilot_cases()
        self.assertEqual(len(cases), 10)
        for ident, c in cases.items():
            with self.subTest(case_id=ident):
                spans = clarification_spans(c['original_rag_answer'])
                self.assertEqual([s['quote'] for s in spans], expected.get(ident, []))
                self.assertFalse(clarification_only(c['original_rag_answer'], spans))

    def test_three_saved_pilot_maps_preserve_all_other_claims(self):
        cases = saved_pilot_cases()
        for run in ('mtrag_multiturn_pilot10_JEV_20261124',
                    'mtrag_multiturn_validation10_JEV_20261124_01',
                    'mtrag_cost_validation10_JEV_20261124_01'):
            saved = json.loads((ROOT / 'result/error_classification' / run / 'run/predictions_by_query.json').read_text())
            for ident, c in cases.items():
                with self.subTest(run=run, case_id=ident):
                    original = saved[ident]['answer_source_map']
                    raw = dict(claims=original['claims'], reason=original.get('reason', 'Saved map replay'))
                    snapshot = copy.deepcopy(raw)
                    result = normalize_answer_sources(raw, c)
                    spans = clarification_spans(c['original_rag_answer'])
                    expected = [claim['claim_id'] for claim in original['claims']
                        if not excluded_quote(c['original_rag_answer'], claim.get('answer_quote'), spans)]
                    self.assertEqual([claim['claim_id'] for claim in result['claims']], expected)
                    self.assertEqual(raw, snapshot)

    def test_select_legacy_help_offer_claim_is_removed_not_sql_advice(self):
        ident = 'Vector:1c041ce47a81941c26899fdf08bde961#1'
        c = saved_pilot_cases()[ident]
        path = ROOT / 'result/error_classification/mtrag_multiturn_validation10_JEV_20261124_01/run/predictions_by_query.json'
        raw = json.loads(path.read_text())[ident]['answer_source_map']
        result = normalize_answer_sources(raw, c)
        self.assertEqual([claim['claim_id'] for claim in result['excluded_clarification_claims']], ['c16'])
        self.assertEqual(len(result['claims']), 15)
        self.assertTrue(any('LIMIT' in claim['answer_quote'] for claim in result['claims']))
        self.assertTrue(any('permissions' in claim['answer_quote'] for claim in result['claims']))

    def test_findings_on_conditional_help_offer_are_filtered(self):
        answer = 'The count is 18. ' + FOLLOWUP
        raw = {'findings': [dict(code='E16', answer_quote=FOLLOWUP),
                            dict(code='E16', answer_quote='The count is 18.')]}
        errors, excluded = filter_findings(raw, answer, clarification_spans(answer))
        self.assertFalse(errors)
        self.assertEqual(len(excluded), 1)
        self.assertEqual(raw['findings'][0]['answer_quote'], 'The count is 18.')

    def test_request_forms(self):
        for text in ('Please clarify your question.', 'Could you provide more context?',
                     'Can you clarify what you mean by 18-year-old?',
                     'What do you mean by protection?', 'Could you clarify whether the amount is 18?'):
            with self.subTest(text=text):
                self.assertTrue(clarification_only(text, clarification_spans(text)))

    def test_fact_followed_by_request_keeps_fact_and_exact_offsets(self):
        answer = 'Protection ends at 18. ' + REQUEST
        spans = clarification_spans(answer)
        self.assertEqual(len(spans), 1)
        self.assertEqual(answer[spans[0]['start']:spans[0]['end']], REQUEST)
        c = case(answer)
        result = normalize_answer_sources({'claims': [], 'reason': 'No extraction'}, c)
        self.assertTrue(result['validation_errors'])
        self.assertEqual([g['marker'] for g in result['coverage_gaps']], ['18'])

    def test_factual_prefix_in_same_sentence_remains_checked(self):
        for prefix in ('Protection ends at 18, ', 'Since protection ends at 18, '):
            text = prefix + 'please clarify your question.'
            spans = clarification_spans(text)
            self.assertEqual(spans[0]['quote'], 'please clarify your question.')
            self.assertFalse(excluded_quote(text, '18', spans))

    def test_requests_cannot_hide_attached_assertions(self):
        for text in ('Please clarify: protection ends at 18.',
                     'Please clarify your question because protection ends at 18.',
                     'Could you clarify whether this applies, protection ends at 18.',
                     'Please clarify your question and protection stops at 18.'):
            with self.subTest(text=text):
                self.assertFalse(clarification_only(text, clarification_spans(text)))
                self.assertTrue(normalize_answer_sources({'claims': []}, case(text))['coverage_gaps'])

    def test_negative_availability_assertion_is_still_factual(self):
        text = 'No information is provided. Could you provide more context?'
        result = normalize_answer_sources({'claims': []}, case(text))
        self.assertEqual([g['marker'] for g in result['coverage_gaps']], ['No'])

    def test_source_map_only_request_makes_no_calls(self):
        result, audit = map_answer_sources(None, case(REQUEST), 2)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['claims'], [])
        self.assertEqual(result['coverage_gaps'], [])
        self.assertEqual(audit, [])

    def test_obsolete_request_claim_is_removed_without_factual_validation(self):
        c = case(REQUEST)
        item = unknown_claim(c, 'request', REQUEST)
        item.update(source_status='matched', source_matches=[{'ref': 'G:invented', 'quote': 'invented'}])
        result = normalize_answer_sources({'claims': [item]}, c)
        self.assertEqual(result['claims'], [])
        self.assertFalse(result['validation_errors'])
        self.assertEqual(result['excluded_clarification_claims'][0]['claim_id'], 'request')

    def test_mixed_span_claim_is_not_dropped(self):
        answer = 'Protection ends at 18. ' + REQUEST
        c = case(answer)
        result = normalize_answer_sources({'claims': [unknown_claim(c, 'mixed', answer)]}, c)
        self.assertEqual(len(result['claims']), 1)
        self.assertEqual(result['claims'][0]['answer_quote'], answer)

    def test_generation_only_request_is_unassessed_without_calls(self):
        c = case(REQUEST)
        original = copy.deepcopy(c)
        result, audit = assess_generation(None, c, facts(), trace(c), 2)
        self.assertFalse(result['validation_errors'])
        self.assertEqual(result['generation_skipped_reason'], 'pure_clarification_request')
        self.assertTrue(all(v['status'] == 'unknown' for v in result['checks'].values()))
        self.assertEqual(result['linked_findings'], [])
        self.assertEqual(audit, [])
        self.assertEqual(c, original)

    def test_numerical_and_chronological_findings_on_request_are_excluded(self):
        for code in ('E15', 'E16'):
            c = case('Protection ends at 18. ' + REQUEST)
            raw = {'findings': [dict(code=code, answer_quote=REQUEST, reason='Only the request number.', evidence=[])],
                   'requirements': [dict(fact_id='revenue', response_behavior='unknown',
                        acknowledged_limitation=False, answer_assertion=c['original_rag_answer'], limitation_quote=None)],
                   'reason': 'Explicit non-factual request only.'}
            result = normalize_generation(raw, c, facts(), trace(c))
            self.assertEqual(result['checks'][code]['status'], 'unknown')
            self.assertEqual(len(result['excluded_clarification_findings']), 1)
            self.assertEqual(result['linked_findings'], [])

    def test_factual_finding_retained(self):
        answer = 'Protection ends at 18. ' + REQUEST
        raw = {'findings': [{'code': 'E16', 'answer_quote': 'Protection ends at 18.'}]}
        errors, excluded = filter_findings(raw, answer, clarification_spans(answer))
        self.assertFalse(errors)
        self.assertFalse(excluded)
        self.assertEqual(len(raw['findings']), 1)

    def test_legacy_explicit_request_evidence_is_excluded(self):
        answer = 'Protection ends at 18. ' + REQUEST
        raw = {'findings': [{'code': 'E16', 'evidence': [{'source': 'original_rag_answer', 'quote': REQUEST}]}]}
        errors, excluded = filter_findings(raw, answer, clarification_spans(answer))
        self.assertFalse(errors)
        self.assertEqual(len(excluded), 1)
        self.assertEqual(raw['findings'], [])

    def test_invalid_finding_anchor_is_not_accepted(self):
        raw = {'findings': [{'code': 'E16', 'answer_quote': 'invented text'}]}
        errors, _ = filter_findings(raw, REQUEST, [])
        self.assertTrue(errors)
        self.assertEqual(raw['findings'], [])

    def test_repeated_number_in_fact_and_request_cannot_be_globally_excluded(self):
        text = 'Protection ends at 18. ' + REQUEST
        self.assertFalse(excluded_quote(text, '18', clarification_spans(text)))

    def test_compact_packet_retains_original_answer_and_exclusion(self):
        c = case(REQUEST)
        packet = compact_case(c, facts(), {}, {})
        self.assertEqual(packet['evaluated_answer'], REQUEST)
        self.assertEqual(packet['excluded_clarifications'][0]['quote'], REQUEST)

    def test_fresh_finding_schema_requires_exact_answer_anchor(self):
        shape = {'schema': {'properties': {'findings': {'items': {'properties': {}, 'required': []}}}}}
        add_finding_anchor(shape)
        self.assertIn('answer_quote', shape['schema']['properties']['findings']['items']['required'])

    def test_skipped_generation_is_not_reported_as_fully_assessed(self):
        result = dict(supported_failures=[], all_supported_failures=[], stage_validation_errors={},
            conversation_resolution={'status': 'resolved'}, generation_skipped_reason='pure_clarification_request',
            excluded_clarifications=clarification_spans(REQUEST))
        finalize_detection(result)
        self.assertTrue(result['final_detection']['technical_validation_passed'])
        self.assertFalse(result['final_detection']['technical_assessment_complete'])
        self.assertEqual(detection_view(result)['excluded_clarifications'][0]['quote'], REQUEST)

    def test_optional_e10_guard_retains_its_required_result_block_when_skipped(self):
        c = case(REQUEST)
        result, _ = assess_generation(None, c, facts(), trace(c), 2, e10_conversion_guard=True)
        self.assertIn('e10_conversion_guard', result)
        self.assertFalse(result['validation_errors'])

    def test_single_turn_numeric_coverage_policy_is_unchanged(self):
        c = case(REQUEST)
        c.pop('_classification_context')
        c['pipeline_metadata'].pop('history_evidence_policy')
        result = normalize_answer_sources({'claims': []}, c)
        self.assertNotIn('excluded_clarifications', result)


if __name__ == '__main__':
    unittest.main()
