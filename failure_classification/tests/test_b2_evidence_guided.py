"""Reference isolation, adaptive observations, static fairness, recovery and classifier integration."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from Question_generation.B2 import evidence_guided as b2, evidence_prompts as prompts
from Question_generation.B2.evidence_inputs import prepare_case, evidence_scopes, classifier_input, load_evidence_cases
from Question_generation.B2.inputs import load_cases
from Question_generation.B2.build_viewer import render_report


def source_row():
    return {'case_id': 'Raptor:c#1', 'id': 'c', 'turn': 1, 'method': 'Raptor', 'conversation_number': 'C11',
            'question': 'What are revenue and costs?', 'answer': 'Revenue is 10.',
            'gold': 'SECRET REFERENCE ANSWER', 'gold_documents': [{'id': 'g', 'text': 'SECRET GOLD PASSAGE'}],
            'history': [], 'contexts': ['Revenue is 10. Costs are 6.'],
            'selected_passages': [{'id': 'p', 'text': 'Revenue is 10. Costs are 6.', 'annotator': 'SECRET ANNOTATOR'}],
            'original_retrieved_candidates': None, 'retrieved_documents': [{'id': 'later', 'text': 'LATER EXPERIMENT'}],
            'retrieval_experiment': {'candidates': [{'text': 'LATER EXPERIMENT'}]},
            'gold_failure_type': 'SECRET LABEL', 'failure_types': ['SECRET LABEL'],
            'judge_evaluation': {'reasoning': 'JUDGE REASON NOT AN OBSERVATION'}}


def prepared():
    row = source_row()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'data.json'
        path.write_text(json.dumps([row]), encoding='utf-8')
        return prepare_case(row, load_cases(path)[0])


def assessment():
    return {'targets': [{'target_id': 't1', 'requirement': 'Requested costs',
                         'why_material': 'User explicitly asks for costs.',
                         'uncertainty': 'Whether costs were available but omitted.'}], 'limitations': ['Original candidates unavailable.']}


def plan(scope='selected_context'):
    return {'stop': False, 'reason': 'Inspect availability before attributing the omission.', 'target_id': 't1',
            'scope': scope, 'category': 'missing_information_questions',
            'check_type': 'evidence_availability', 'anchor': {'source': 'question', 'quote': 'costs'},
            'question': 'What costs are reported?' if scope == 'selected_context' else 'Does the original answer report costs?',
            'factual_target': 'Costs requested by the user',
            'expected_information_gain': 'Distinguish available information from an omission in the original answer.'}


class FakeRunner:
    model_settings = {'question_generation': {'model': 'test'}, 'question_review': {'model': 'test'}}
    answer_model = 'test'

    def __init__(self, *, fail_verify=False):
        self.calls = []
        self.fail_verify = fail_verify

    def call_json(self, role, prompt, payload, validator):
        self.calls.append((role, copy.deepcopy(payload)))
        if role == 'evidence_assessment':
            value = assessment()
        elif role == 'question_generation':
            if prompt == prompts.STATIC_PROMPT:
                value = {'questions': [plan(), plan('original_answer')], 'reason': 'Compare input evidence and original answer.'}
            else:
                previous = payload['previous_diagnostic_turns']
                if previous:
                    assert previous[-1]['evidence_verification']['status'] == 'supported'
                    assert previous[0]['response'] == 'Costs are 6.'
                value = (plan() if not previous else plan('original_answer') if len(previous) == 1 else
                         {'stop': True, 'reason': 'Availability and omission have been inspected; original candidates are missing.'})
        elif role == 'question_review':
            value = {'accepted': True, 'reason': 'This scoped check addresses a requested cost.',
                     'factual_target': 'Requested costs' if not payload['candidate'].get('stop') else ''}
        elif role == 'record_answer':
            if payload['scope'] == 'selected_context':
                value = {'answer': 'Costs are 6.', 'abstained': False,
                         'evidence': [{'chunk_id': 'p', 'quote': 'Costs are 6.'}]}
            else:
                value = {'answer': 'The original answer only reports revenue.', 'abstained': False,
                         'evidence': [{'chunk_id': 'original_answer', 'quote': 'Revenue is 10.'}]}
        elif role == 'record_verification':
            if self.fail_verify:
                self.fail_verify = False
                raise RuntimeError('temporary verification service failure')
            value = {'status': 'supported', 'reason': 'The scoped record supports the reported observation.',
                     'evidence': payload['proposed_answer']['evidence']}
        else:
            raise AssertionError(role)
        validator(value)
        return value


def fake_classifier(case, turns, runner, strategy, directory):
    assert all(t.get('evidence_verification') for t in turns)
    return {'attribution_status': 'partially_established', 'primary_failure': None,
            'supported_failures': ['E12'], 'answer_defect': {'summary': 'Costs omitted.'}}


class EvidenceGuidedTests(unittest.TestCase):
    def test_comparison_scopes_have_source_labels_and_exclude_gold(self):
        case = prepared()
        scopes = evidence_scopes(case)
        support = scopes['answer_support']
        self.assertEqual({p['source'] for p in support}, {'original_question', 'original_answer', 'selected_context'})
        self.assertNotIn('SECRET', json.dumps(support))
        self.assertNotIn('SECRET', json.dumps(scopes['turn_alignment']))
        self.assertEqual(len({p['chunk_id'] for p in support}), len(support))
        case['generation_context'] = None
        self.assertIsNone(evidence_scopes(case)['answer_support'])
        self.assertIsNotNone(evidence_scopes(case)['turn_alignment'])
        case['generation_context'] = []
        self.assertIsNotNone(evidence_scopes(case)['answer_support'])

    def test_question_anchor_must_come_from_original_question_or_answer(self):
        case = prepared()
        for anchor in ({'source': 'reference_answer', 'quote': 'SECRET REFERENCE ANSWER'},
                       {'source': 'original_rag_answer', 'quote': 'Invented original claim'}):
            with self.subTest(anchor=anchor), self.assertRaisesRegex(ValueError, 'Anchor must quote'):
                b2.validate_plan(dict(plan(), anchor=anchor), case, assessment(), [])

    def test_claim_support_and_turn_alignment_use_comparison_scopes(self):
        case = prepared()
        value = dict(plan(), check_type='claim_support', scope='answer_support',
                     anchor={'source': 'original_rag_answer', 'quote': 'Revenue is 10.'},
                     question='Do selected passages support the original revenue claim?')
        b2.validate_plan(value, case, assessment(), [])
        with self.assertRaisesRegex(ValueError, 'Claim support must compare'):
            b2.validate_plan(dict(value, scope='selected_context'), case, assessment(), [])
        alignment = dict(plan(), check_type='turn_alignment', scope='turn_alignment',
                         question='Does the answer address the requested costs or only revenue?')
        b2.validate_plan(alignment, case, assessment(), [])
        with self.assertRaisesRegex(ValueError, 'Turn alignment must compare'):
            b2.validate_plan(dict(alignment, scope='original_answer'), case, assessment(), [])

    def test_support_answer_cannot_use_original_claim_as_its_own_support(self):
        payload = b2.answer_payload(prepared(), dict(plan(), scope='answer_support'))
        claim = {'chunk_id': 'original_answer:original_answer', 'quote': 'Revenue is 10.'}
        support = {'chunk_id': 'selected_context:p', 'quote': 'Revenue is 10.'}
        answer = {'answer': 'The selected passage supports the revenue statement.', 'abstained': False,
                  'evidence': [claim]}
        with self.assertRaisesRegex(ValueError, 'distinct original sources'):
            b2.validate_scoped_answer(answer, payload)
        answer['evidence'].append(support)
        b2.validate_scoped_answer(answer, payload)
        with self.assertRaisesRegex(ValueError, 'distinct original sources'):
            b2.validate_verification({'status': 'supported', 'reason': 'Matched', 'evidence': [claim]},
                                    answer, payload['scoped_records'], payload)
        b2.validate_verification({'status': 'supported', 'reason': 'The selected quote supports this claim.',
                                 'evidence': [claim, support]}, answer, payload['scoped_records'], payload)

    def test_turn_alignment_requires_current_question_and_answer_quotes(self):
        payload = b2.answer_payload(prepared(), dict(plan(), scope='turn_alignment'))
        answer = {'answer': 'The answer only addresses revenue, leaving requested costs unmet.', 'abstained': False,
                  'evidence': [{'chunk_id': 'original_answer:original_answer', 'quote': 'Revenue is 10.'}]}
        with self.assertRaisesRegex(ValueError, 'distinct original sources'):
            b2.validate_scoped_answer(answer, payload)
        answer['evidence'].append({'chunk_id': 'original_question:current_question',
                                   'quote': 'What are revenue and costs?'})
        b2.validate_scoped_answer(answer, payload)

    def test_direct_comparison_loop_uses_verified_answer_to_decide_next_question(self):
        case = prepared()
        case['original_rag_answer'] = 'Revenue is 10. Costs are 9.'
        claim = {'chunk_id': 'original_answer:original_answer', 'quote': 'Costs are 9.'}
        support = {'chunk_id': 'selected_context:p', 'quote': 'Costs are 6.'}

        class ComparisonRunner(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role not in {'question_generation', 'record_answer', 'record_verification'}:
                    return super().call_json(role, prompt, payload, validator)
                self.calls.append((role, copy.deepcopy(payload)))
                if role == 'question_generation':
                    assert payload['question_answer_focus']['rag_answer'] == case['original_rag_answer']
                    if payload['previous_diagnostic_turns']:
                        old = payload['previous_diagnostic_turns'][0]
                        assert old['response'] == 'No. The selected passage gives costs of 6, whereas the original answer says 9.'
                        assert old['evidence_verification']['status'] == 'supported'
                        value = {'stop': True, 'reason': 'The cost-claim discrepancy is resolved; no further useful target remains.'}
                    else:
                        value = dict(plan(), scope='answer_support', check_type='claim_support',
                            category='claim_verification_questions',
                            anchor={'source': 'original_rag_answer', 'quote': 'Costs are 9.'},
                            question='Do the selected passages support the original answer’s claim that costs are 9?')
                elif role == 'record_answer':
                    assert {r['source'] for r in payload['scoped_records']} == {'original_question', 'original_answer', 'selected_context'}
                    assert 'SECRET' not in json.dumps(payload)
                    value = {'answer': 'No. The selected passage gives costs of 6, whereas the original answer says 9.',
                             'abstained': False, 'evidence': [claim, support]}
                else:
                    value = {'status': 'supported', 'reason': 'The separate original-answer and context quotes establish this discrepancy.',
                             'evidence': [claim, support]}
                validator(value)
                return value

        runner = ComparisonRunner()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(case, runner, directory, classifier=fake_classifier)
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(len(record['turns']), 1)
        turn = record['turns'][0]
        self.assertEqual(turn['check_type'], 'claim_support')
        self.assertEqual(turn['anchor']['quote'], 'Costs are 9.')
        self.assertEqual(turn['evidence_scope'], 'answer_support')
        # "supported" refers to the diagnostic comparison, not the original false claim.
        self.assertEqual(turn['evidence_verification']['status'], 'supported')

    def test_reference_assisted_projection_excludes_labels_and_later_retrieval(self):
        case = prepared()
        raw = json.dumps(case)
        self.assertIn('SECRET REFERENCE ANSWER', raw)
        self.assertIn('SECRET GOLD PASSAGE', raw)
        for hidden in ('SECRET ANNOTATOR', 'SECRET LABEL', 'LATER EXPERIMENT', 'JUDGE REASON'):
            self.assertNotIn(hidden, raw)
        self.assertIsNone(case['original_retrieved_candidates'])
        self.assertTrue(case['trace_status']['retrieved_candidates'].startswith('missing'))
        self.assertIsNone(evidence_scopes(case)['retrieved_candidates'])

    def test_scope_isolation_keeps_gold_out_of_selected_answer_and_verification(self):
        case = prepared()
        payload = b2.answer_payload(case, plan())
        self.assertNotIn('SECRET', json.dumps(payload))
        self.assertEqual(payload['scoped_records'], case['generation_context'])
        for scope in ('reference_documents', 'reference_answer'):
            with self.assertRaisesRegex(ValueError, 'evaluator-only'):
                b2.answer_payload(case, plan(scope))
            with self.assertRaisesRegex(ValueError, 'evaluator-only'):
                b2.validate_plan(plan(scope), case, assessment(), [])

    def test_missing_scope_and_repeated_target_scope_are_rejected(self):
        case = prepared()
        with self.assertRaisesRegex(ValueError, 'missing evidence scope'):
            b2.validate_plan(plan('retrieved_candidates'), case, assessment(), [])
        with self.assertRaisesRegex(ValueError, 'already investigated'):
            b2.validate_plan(plan(), case, assessment(), [plan()])
        b2.validate_plan(plan('original_answer'), case, assessment(), [plan()])

    def test_explicit_candidates_do_not_automatically_mean_complete(self):
        row = source_row()
        row['original_retrieved_candidates'] = [{'id': 'p', 'text': 'Recorded candidate.', 'doc_id': 'd'}]
        case = prepare_case(row, prepared())
        self.assertTrue(case['trace_status']['retrieved_candidates'].startswith('unknown'))
        row['trace_status'] = {'retrieved_candidates': 'complete: recorded original pool'}
        case = prepare_case(row, prepared())
        self.assertTrue(case['trace_status']['retrieved_candidates'].startswith('complete'))
        self.assertEqual(case['original_retrieved_candidates'][0]['doc_id'], 'd')

    def test_exact_trace_match_requires_matching_question_answer_passages_and_history(self):
        row = source_row()
        row['generation_trace'] = {'status': 'exact_match', 'turn': {
            'question': row['question'], 'answer': row['answer'], 'history': [], 'passages': row['selected_passages']}}
        self.assertTrue(prepare_case(row, prepared())['evidence_policy']['selected_context_exact_trace_match'])
        row['generation_trace']['turn']['answer'] = 'A different answer.'
        self.assertFalse(prepare_case(row, prepared())['evidence_policy']['selected_context_exact_trace_match'])

    def test_cross_scope_quotes_and_supported_abstentions_are_rejected(self):
        answer = {'answer': 'Cannot establish costs.', 'abstained': True, 'evidence': []}
        with self.assertRaisesRegex(ValueError, 'abstention'):
            b2.validate_verification({'status': 'supported', 'reason': 'Observed',
                                     'evidence': [{'chunk_id': 'p', 'quote': 'Costs are 6.'}]},
                                    answer, prepared()['generation_context'])
        with self.assertRaisesRegex(ValueError, 'exact substring'):
            b2.validate_verification({'status': 'supported', 'reason': 'Observed',
                                     'evidence': [{'chunk_id': 'g', 'quote': 'SECRET GOLD PASSAGE'}]},
                                    dict(answer, abstained=False), prepared()['generation_context'])

    def test_dynamic_next_question_sees_actual_answer_and_independent_review(self):
        runner = FakeRunner()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
        self.assertEqual(record['status'], 'complete')
        self.assertEqual([t['evidence_scope'] for t in record['turns']], ['selected_context', 'original_answer'])
        self.assertEqual(len(record['turns']), 2)  # stops before the maximum of three
        plans = [p for role, p in runner.calls if role == 'question_generation']
        self.assertEqual(plans[0]['previous_diagnostic_turns'], [])
        self.assertEqual(plans[1]['previous_diagnostic_turns'][0]['response'], 'Costs are 6.')
        self.assertIn('evidence_verification', plans[1]['previous_diagnostic_turns'][0])

    def test_static_questions_and_reviews_are_locked_before_any_answers(self):
        runner = FakeRunner()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(prepared(), runner, directory, strategy='static', classifier=fake_classifier)
        roles = [role for role, _ in runner.calls]
        self.assertEqual(roles.count('question_generation'), 1)
        last_review = max(i for i, role in enumerate(roles) if role == 'question_review')
        self.assertLess(last_review, roles.index('record_answer'))
        self.assertEqual(len(record['turns']), 2)
        for role, payload in runner.calls:
            if role == 'question_review':
                self.assertTrue(all('response' not in t for t in payload['previous_diagnostic_turns']))

    def test_recovery_reuses_answer_when_verification_failed(self):
        runner = FakeRunner(fail_verify=True)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'temporary verification'):
                b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            saved = json.loads((Path(directory) / 'record.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['status'], 'error')
            self.assertEqual(len(saved['turns']), 1)
            b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            self.assertEqual(sum(role == 'record_answer' for role, _ in runner.calls), 2)
            before = len(runner.calls)
            b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            self.assertEqual(len(runner.calls), before)

    def test_recovery_reuses_pending_question_when_answering_failed(self):
        runner = FakeRunner()
        original = runner.call_json
        failed = []
        def fail_once(role, *args):
            if role == 'record_answer' and not failed:
                failed.append(True)
                raise RuntimeError('answer service failed')
            return original(role, *args)
        runner.call_json = fail_once
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            self.assertIn('pending_question', json.loads((Path(directory) / 'record.json').read_text(encoding='utf-8')))
            b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
        self.assertEqual(sum(role == 'question_generation' for role, _ in runner.calls), 3)

    def test_review_exhaustion_finishes_with_audited_partial_diagnostics(self):
        class RejectStopRunner(FakeRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'question_review' and payload['candidate'].get('stop'):
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = {'accepted': False, 'reason': 'Reviewer suggests another check but has not accepted a distinct question.',
                             'factual_target': ''}
                    validator(value)
                    return value
                return super().call_json(role, prompt, payload, validator)

        runner = RejectStopRunner()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            output = Path(directory) / 'record.json'
            before = output.read_bytes()
            b2.run_case(prepared(), runner, directory, classifier=fake_classifier)
            self.assertEqual(output.read_bytes(), before)
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(len(record['turns']), 2)
        self.assertTrue(record['diagnostics_partial'])
        self.assertEqual(record['stop_reason'], 'question_review_exhausted')
        self.assertFalse(record['draft_review_exhaustion']['reviewer_approved_stop'])
        self.assertEqual(record['draft_review_exhaustion']['unused_probe_budget'], 1)
        drafts = [payload for role, payload in runner.calls if role == 'question_generation']
        self.assertEqual(len(drafts[-1]['rejected_drafts']), 2)
        self.assertTrue(all('candidate' in d for d in drafts[-1]['rejected_drafts']))
        self.assertIn('final_attribution', record)

    def test_legacy_review_exhaustion_resumes_attribution_without_new_model_probes(self):
        case = prepared()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(case, FakeRunner(), directory, classifier=fake_classifier)
            retained = copy.deepcopy(record['turns'])
            record.update(status='error', error='ValueError: ' + b2.LEGACY_DRAFT_ERROR)
            record.pop('final_attribution')
            record.pop('diagnostics_complete')
            record['review_decisions'].extend([
                {'accepted': False, 'stop': False, 'question': 'No useful extra question', 'reason': 'Redundant'},
                {'accepted': False, 'stop': True, 'question': None, 'reason': 'Try another scope'},
                {'accepted': False, 'stop': False, 'question': 'Alternative is redundant too', 'reason': 'Stop instead'}])
            path = Path(directory) / 'record.json'
            path.write_text(json.dumps(record), encoding='utf-8')
            runner = FakeRunner()
            runner.call_json = Mock(side_effect=AssertionError('Accepted probes must not be regenerated'))
            classifier = Mock(side_effect=fake_classifier)
            recovered = b2.run_case(case, runner, directory, classifier=classifier)
        runner.call_json.assert_not_called()
        classifier.assert_called_once()
        self.assertEqual(recovered['turns'], retained)
        self.assertTrue(recovered['diagnostics_partial'])
        self.assertEqual(recovered['status'], 'complete')
        self.assertNotIn('error', recovered)

    def test_partial_diagnostics_are_present_in_compact_results_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            case = prepared()
            record = b2.run_case(case, FakeRunner(), output / 'cases' / 'case_001', classifier=fake_classifier)
            b2.mark_review_exhausted(record, 3)
            (output / 'cases' / 'case_001' / 'record.json').write_text(json.dumps(record), encoding='utf-8')
            b2.collect_results(output, [case], 'dynamic')
            summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            compact = json.loads((output / 'qa_results.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['completed_cases'], 1)
        self.assertEqual(summary['partial_diagnostics_cases'], 1)
        self.assertTrue(compact[0]['diagnostics_partial'])
        self.assertEqual(compact[0]['termination_reason'], 'draft_review_exhausted')

    def test_changed_evidence_cannot_resume_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            b2.run_case(prepared(), FakeRunner(), directory, classifier=fake_classifier)
            changed = prepared()
            changed['reference_answer'] = 'Changed reference'
            with self.assertRaisesRegex(ValueError, 'Checkpoint evidence/settings differ'):
                b2.run_case(changed, FakeRunner(), directory, classifier=fake_classifier)

    def test_classification_keeps_reference_and_probe_answers_out_of_generator_input(self):
        case = prepared()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(case, FakeRunner(), directory, classifier=fake_classifier)
        value = classifier_input(case, record['turns'])
        self.assertEqual(value['generation_context'], case['generation_context'])
        self.assertNotIn('SECRET', json.dumps(value['generation_context']))
        self.assertEqual(value['gold_answer'], 'SECRET REFERENCE ANSWER')
        self.assertEqual(len(value['probe_observations']), 2)
        self.assertIsNone(value['retrieved_candidates'])

    def test_viewer_shows_actual_scopes_and_classifier_output_without_relabelling_old_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(prepared(), FakeRunner(), directory, classifier=fake_classifier)
        html = render_report([{'conversation_id': 'c', 'answer_mode': b2.MODE, 'failed_turns': [record]}], {}, 'test')
        self.assertIn('Final failure attribution', html)
        self.assertIn('Reference-assisted diagnostics', html)
        self.assertIn('Answered from original answer', html)
        self.assertIn('Scoped answer review: supported', html)
        self.assertNotIn('Possible generation omission:', html)  # no category-only causal lead

    def test_no_probe_baseline_still_runs_the_same_classifier(self):
        runner = FakeRunner()
        with tempfile.TemporaryDirectory() as directory:
            record = b2.run_case(prepared(), runner, directory, strategy='none', classifier=fake_classifier)
        self.assertEqual(record['turns'], [])
        self.assertEqual(runner.calls, [])
        self.assertIn('final_attribution', record)

    def test_selects_all_failed_turns_for_distinct_conversations(self):
        rows = [source_row() for _ in range(3)]
        rows[1].update(case_id='Raptor:c#2', turn=2)
        rows[2].update(case_id='Raptor:d#1', id='d')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            path.write_text(json.dumps(rows), encoding='utf-8')
            self.assertEqual(len(load_evidence_cases(path, 1)), 2)


class RunnerBridgeTests(unittest.TestCase):
    def runner(self, replies, output=None):
        def create(**kwargs):
            value = next(replies)
            return SimpleNamespace(model='test-provider', usage=SimpleNamespace(prompt_tokens=7, completion_tokens=5, total_tokens=12),
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=create))))
        return b2.EvidenceGuidedRunner(client, 'test', 'test', 'test', 'test', output=output), client

    def test_classifier_bridge_runs_normalization_and_validation_and_uses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, client = self.runner(iter([{'value': 'raw'}]), directory)
            request = dict(stage='test', prompt='Test prompt', validator=lambda v: v['value'] == 'normalized',
                           normalizer=lambda v: ({'value': 'normalized'}, ['value']), max_completion_tokens=300)
            self.assertEqual(runner.ask_json(**request)['parsed']['value'], 'normalized')
            self.assertTrue(runner.ask_json(**request)['cache_hit'])
            self.assertEqual(client.chat.completions.create.call_count, 1)
            self.assertEqual(runner.usage['final_attribution']['total_tokens'], 12)

    def test_actual_e1_e16_classifier_accepts_original_evidence_and_returns_validated_omission(self):
        case = prepared()
        quote = lambda source, item_id, text: dict(source=source, item_id=item_id, quote=text, observation='Original record')
        evidence = [quote('original_rag_answer', None, 'Revenue is 10.'),
                    quote('generation_context', 'p', 'Costs are 6.')]
        first = {'requirements': [{
            'requirement': 'Revenue and costs', 'answerability': 'answerable',
            'reason': 'The selected passage gives revenue 10 and costs 6.', 'response_behavior': 'answered',
            'acknowledged_limitation': False, 'limitation_quote': None,
            'answer_assertion': 'Revenue is 10.', 'evidence': ['answer', 'context_1']}]}
        attribution = {'answer_defect': {'status': 'defect', 'summary': 'Requested costs were omitted.'},
            'candidate_failures': [{'code': 'E12', 'status': 'supported', 'key_points': ['Costs omitted despite supplied support.'], 'evidence': evidence}],
            'primary_failure': 'E12', 'primary_reason': 'Costs were requested and supplied, but the answer reports only revenue.',
            'primary_evidence': evidence, 'attribution_status': 'established',
            'generation_assessment': {'answerability': 'answerable', 'response_behavior': 'answered',
                'reason': 'The answer omits costs despite the supplied cost fact.', 'evidence': evidence,
                'checks': {f'E{i}': {'status': 'defect' if i == 12 else 'no_defect',
                                    'reason': 'Supplied costs omitted.' if i == 12 else 'No separate defect established.'}
                           for i in range(10, 17)}}}
        runner, client = self.runner(iter([first, attribution]))
        with tempfile.TemporaryDirectory() as directory:
            result = b2.classify_record(case, [], runner, 'dynamic', Path(directory))
            self.assertTrue((Path(directory) / 'attribution_audit.json').exists())
        self.assertEqual(result['primary_failure'], 'E12')
        self.assertEqual(result['supported_failures'], ['E12'])
        self.assertEqual(client.chat.completions.create.call_count, 2)
        prompt = client.chat.completions.create.call_args_list[0].kwargs['messages'][0]['content']
        self.assertNotIn('SECRET', prompt)  # gold stays out of answerability assessment


class ManifestRecoveryTests(unittest.TestCase):
    def test_known_recovery_upgrade_preserves_previous_manifest_and_is_idempotent(self):
        old = {'implementation_sha256': next(iter(b2.RECOVERABLE_IMPLEMENTATIONS)),
               'inputs_sha256': 'same-inputs', 'model_settings': {'model': 'same-model'}, 'max_questions': 3}
        new = dict(old, implementation_sha256='new-recovery-implementation')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text(json.dumps(old), encoding='utf-8')
            self.assertTrue(b2.check_manifest_compatibility(path, new))
            self.assertFalse(b2.check_manifest_compatibility(path, new))
            audit = json.loads((path.parent / 'compatibility_history.json').read_text(encoding='utf-8'))
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]['previous_manifest'], old)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), new)

    def test_upgrade_cannot_accept_changed_models_inputs_budget_or_unknown_code(self):
        old = {'implementation_sha256': next(iter(b2.RECOVERABLE_IMPLEMENTATIONS)),
               'inputs_sha256': 'same-inputs', 'model_settings': {'model': 'same-model'}, 'max_questions': 3}
        for field, value in [('inputs_sha256', 'different'), ('model_settings', {'model': 'other'}),
                             ('max_questions', 2)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'manifest.json'
                path.write_text(json.dumps(old), encoding='utf-8')
                before = path.read_bytes()
                new = dict(old, implementation_sha256='new-code', **{field: value})
                with self.assertRaisesRegex(ValueError, 'Saved evidence/settings/implementation differ'):
                    b2.check_manifest_compatibility(path, new)
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse((path.parent / 'compatibility_history.json').exists())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text(json.dumps(dict(old, implementation_sha256='unknown-old-code')), encoding='utf-8')
            with self.assertRaises(ValueError):
                b2.check_manifest_compatibility(path, dict(old, implementation_sha256='new-code'))


if __name__ == '__main__':
    unittest.main()
