"""Conditional routing, trusted observations, stable probe IDs and alignment distinctions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import evidence_guided as b2
from Question_generation.B2.evidence_inputs import classifier_input, evidence_scopes
from Question_generation.B2.evidence_routing import routing_state, selection_gate
from Question_generation.B2.build_viewer import brief_probe, render_report
from failure_classification.errorclassification.data.case_io import build_case_input
from .test_b2_evidence_guided import prepared, plan, assessment, FakeRunner, fake_classifier
from .test_b2_stage_evidence import prepared_stage, row_with_experiment, stage_plan, StageRunner


def retrieval_turn(coverage='sufficient', *, scope='experiment_retrieval', target='t1', status='supported'):
    return {'target_id': target, 'evidence_scope': scope, 'question': 'Was cost evidence retrieved?',
            'response': 'Scoped evidence finding.', 'check_type': 'retrieval_coverage',
            'rag_trace': {'answer_evidence': []},
            'evidence_verification': {'status': status, 'reason': 'Scoped review.', 'evidence': [], 'finding': {
                'kind': 'retrieval', 'coverage': coverage, 'missing_information': '' if coverage == 'sufficient' else 'Costs unavailable.',
                'useful_passage_ids': ['experiment_retrieved:r1'] if coverage in {'sufficient', 'partial'} else [],
                'reason': 'Relevant cost evidence.'}}}


class RoutingTests(unittest.TestCase):
    def test_selection_requires_same_target_execution_and_verified_positive_coverage(self):
        case = prepared_stage()
        candidate = stage_plan('experiment_selection')
        for prior in ([], [retrieval_turn('none')], [retrieval_turn('unknown')],
                      [retrieval_turn(status='unsupported')], [retrieval_turn(status='uncertain')],
                      [retrieval_turn(target='other')], [retrieval_turn(scope='retrieval_review')]):
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                b2.validate_plan(candidate, case, assessment(), prior)
        for coverage in ('sufficient', 'partial'):
            b2.validate_plan(candidate, case, assessment(), [retrieval_turn(coverage)])
        # Static questions must be fixed before answers; they have no dynamic prerequisite.
        b2.validate_plan(candidate, case, assessment(), [], strategy='static')

    def test_allowed_pairs_exclude_blocked_selection_and_preserve_generation_checks(self):
        case = prepared_stage()
        state = routing_state(evidence_scopes(case), assessment(), [retrieval_turn('none')])
        pairs = {(p['target_id'], p['scope']) for p in state['allowed_target_scope_pairs']}
        self.assertNotIn(('t1', 'experiment_selection'), pairs)
        self.assertIn(('t1', 'answer_support'), pairs)
        self.assertIn(('t1', 'turn_alignment'), pairs)
        self.assertFalse(state['selection_routes'][0]['selection_ready'])
        positive = routing_state(evidence_scopes(case), assessment(), [retrieval_turn()])
        self.assertTrue(positive['selection_routes'][0]['selection_ready'])

    def test_stage_review_requires_quoted_useful_ids_from_the_actual_stage(self):
        payload = b2.answer_payload(prepared_stage(), stage_plan('experiment_retrieval'), assessment())
        evidence = [{'chunk_id': 'original_question:current_question', 'quote': 'costs'},
                    {'chunk_id': 'experiment_retrieved:r1', 'quote': 'costs are 6.'}]
        answer = {'answer': 'Cost evidence was found.', 'abstained': False, 'evidence': evidence}
        finding = retrieval_turn()['evidence_verification']['finding']
        value = {'status': 'supported', 'reason': 'Costs are explicit.', 'evidence': evidence, 'finding': finding}
        b2.validate_verification(value, answer, payload['scoped_records'], payload)
        for ids in ([], ['reference_documents:r1'], ['experiment_retrieved:r2'], ['missing']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                b2.validate_verification(dict(value, finding=dict(finding, useful_passage_ids=ids)),
                                        answer, payload['scoped_records'], payload)
        with self.assertRaises(ValueError):
            b2.validate_verification(dict(value, status='unsupported'), answer, payload['scoped_records'], payload)

    def test_no_coverage_finding_cannot_claim_useful_passages(self):
        payload = b2.answer_payload(prepared_stage(), stage_plan('experiment_retrieval'))
        evidence = [{'chunk_id': p['chunk_id'], 'quote': p['text']} for p in payload['scoped_records']]
        answer = {'answer': 'No useful evidence.', 'abstained': False, 'evidence': evidence}
        finding = retrieval_turn('none')['evidence_verification']['finding']
        value = {'status': 'supported', 'reason': 'Complete supplied pool inspected.', 'evidence': evidence, 'finding': finding}
        b2.validate_verification(value, answer, payload['scoped_records'], payload)
        with self.assertRaises(ValueError):
            b2.validate_verification(dict(value, finding=dict(finding, useful_passage_ids=['experiment_retrieved:r1'])),
                                    answer, payload['scoped_records'], payload)

    def test_alignment_keeps_acknowledgement_distinct_from_resolution(self):
        case = prepared()
        payload = b2.answer_payload(case, dict(plan(), scope='turn_alignment', check_type='turn_alignment'))
        evidence = [{'chunk_id': 'original_question:current_question', 'quote': case['question']},
                    {'chunk_id': 'original_answer:original_answer', 'quote': case['original_rag_answer']}]
        answer = {'answer': 'It answers revenue and leaves costs unresolved.', 'abstained': False, 'evidence': evidence}
        finding = {'kind': 'alignment', 'requested_information': 'Revenue and costs',
                   'answered_information': 'Revenue only', 'relationship': 'partially_addresses',
                   'acknowledges_followup': False, 'reason': 'Costs are not addressed, while revenue is addressed.'}
        verification = {'status': 'supported', 'reason': finding['reason'], 'evidence': evidence, 'finding': finding}
        b2.validate_verification(verification, answer, payload['scoped_records'], payload)
        turn = {'question': 'Does the answer resolve both requested figures?', 'response': answer['answer'],
                'evidence_scope': 'turn_alignment', 'rag_trace': {'answer_evidence': evidence},
                'evidence_verification': verification}
        result = build_case_input(classifier_input(case, [turn]))
        self.assertEqual(result['probe_observations'][0]['diagnostic_finding'], finding)
        self.assertEqual(result['generation_context'], case['generation_context'])
        with self.assertRaises(ValueError):
            b2.validate_verification(dict(verification, status='uncertain'), answer, payload['scoped_records'], payload)

    def test_original_assessment_cannot_inspect_later_experiment_content(self):
        case = prepared_stage()
        case['saved_experiment']['retrieved'][0]['text'] = 'LATER CONTENT MUST NOT DEFINE ORIGINAL NEED'
        projected = b2.assessment_payload(case)
        self.assertNotIn('LATER CONTENT', json.dumps(projected))
        self.assertEqual(projected['question'], case['question'])
        self.assertEqual(projected['generation_context'], case['generation_context'])

    def test_classifier_excludes_unverified_answers_without_renumbering_probes(self):
        case = prepared()
        def turn(scope, status, answer):
            return {'question': answer+'?', 'response': answer, 'evidence_scope': scope,
                    'rag_trace': {'answer_evidence': []}, 'evidence_verification': {'status': status}}
        turns = [turn('experiment_retrieval', 'supported', 'LATER'),
                 turn('answer_support', 'unsupported', 'UNSUPPORTED'),
                 turn('turn_alignment', 'supported', 'PARTIAL'),
                 turn('answer_support', 'uncertain', 'UNCERTAIN')]
        result = classifier_input(case, turns)
        self.assertEqual([p['probe_id'] for p in result['probe_observations']], ['probe_3'])
        self.assertEqual(result['subquestions'], ['PARTIAL?'])
        self.assertNotIn('UNSUPPORTED', json.dumps(result))
        self.assertNotIn('UNCERTAIN', json.dumps(result))
        self.assertNotIn('LATER', json.dumps(result))

    def test_single_scope_omission_comparison_is_rejected_before_api_answer(self):
        with self.assertRaisesRegex(ValueError, 'Omission checks need'):
            b2.validate_plan(dict(plan(), check_type='requested_omission', scope='reference_answer'),
                             prepared(), assessment(), [])

    def test_dynamic_no_evidence_route_stops_without_a_selection_probe(self):
        row = json.loads(json.dumps(row_with_experiment()))
        for record in [*row['retrieval_experiment']['record']['candidates'],
                       *row['reranking_experiment']['record']['selected_passages']]:
            record['text'] = 'Revenue is 10; costs are not provided.'
        case = prepared_stage(row)

        class NoCostRunner(StageRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'question_generation' and payload['previous_diagnostic_turns']:
                    self.calls.append((role, copy.deepcopy(payload)))
                    assert not any(p['scope'] == 'experiment_selection' for p in payload['routing']['allowed_target_scope_pairs'])
                    value = {'stop': True, 'reason': 'No useful cost evidence established; original retrieval is missing.'}
                elif role == 'record_answer':
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = {'answer': 'The later pool does not provide costs.', 'abstained': False, 'evidence': [
                        {'chunk_id': 'original_question:current_question', 'quote': 'costs'},
                        {'chunk_id': 'experiment_retrieved:r1', 'quote': 'costs are not provided.'}]}
                elif role == 'record_verification':
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = {'status': 'supported', 'reason': 'The supplied candidates do not report costs.',
                             'evidence': payload['proposed_answer']['evidence'],
                             'finding': dict(retrieval_turn('none')['evidence_verification']['finding'],
                                             reason='No actual costs given in the candidate pool.')}
                else:
                    return super().call_json(role, prompt, payload, validator)
                validator(value)
                return value

        runner = NoCostRunner()
        with tempfile.TemporaryDirectory() as directory:
            result = b2.run_case(case, runner, directory, budget=6, classifier=fake_classifier)
        self.assertEqual(len(result['turns']), 1)
        self.assertFalse(result['routing_ledger']['selection_routes'][0]['selection_ready'])
        notes, _ = brief_probe(result['turns'][0], result['turns'][0]['question_review'])
        self.assertIn('Skip selection loss', notes['next'])
        page = render_report([{'conversation_id': 'c', 'answer_mode': b2.MODE, 'failed_turns': [result]}], {}, 'fixture')
        self.assertIn('Why selection checks were allowed or blocked', page)
        self.assertIn('Selection check blocked', page)

    def test_partial_or_equivalent_selected_evidence_is_reported_separately_from_id_loss(self):
        runner = StageRunner()
        with tempfile.TemporaryDirectory() as directory:
            result = b2.run_case(prepared_stage(), runner, directory, budget=6, classifier=fake_classifier)
        self.assertEqual(result['turns'][1]['evidence_verification']['finding']['coverage'], 'sufficient')
        # Two reference IDs were dropped, yet equivalent cost information remains.
        self.assertEqual(len(result['saved_experiment_findings']['metrics']['dropped_reference_ids']), 2)
        self.assertTrue(result['routing_ledger']['selection_routes'][0]['selection_investigated'])
        self.assertEqual(result['turns'][1]['evidence_verification']['finding']['useful_passage_ids'], ['experiment_selected:r3'])


if __name__ == '__main__':
    unittest.main()
