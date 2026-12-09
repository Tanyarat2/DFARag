"""Textual context / exact document pooling contracts; no semantic accuracy oracle."""
import copy
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..data.models import ConversationTurn
from ..data.multiturn import build_mtrag_case_input, validate_mtrag_case
from ..evidence.conversation_packet import (cross_turn_diagnostics, interpretation_diagnostics,
    prompt_context, MODES)
from ..evidence.conversation_scope import (normalize_resolution, resolve_information_need,
    append_multiturn_context)
from ..evidence.document_text_pool import (compact_document_prompt, restore_document_segments,
    json_segments, MARKER)
from ..evidence.fact_map import catalog, normalize_trace, retrieval_from_trace
from ..evidence.history_evidence import digest, target_fingerprint
from ..pipeline.staged import StagedFailureClassifier
from ..validation.validator import check_citation, reranking_document_metrics
from .test_offline_reliability import Replies
from tests.test_multiturn_classification import row, resolution, OfflineRunner


def fixture(question='When did he resign?', assistant='Walter Ulbricht.', gold='Egon Krenz.', indices=None):
    r = row(); r.pop('conversation')
    r.update(question=question)
    r['history'] = [dict(role='user', content='Who replaced Erich Honecker?'),
                    dict(role='assistant', content=assistant)]
    if gold is not None:
        r['reference_history'] = [dict(turn_id=1, question=r['history'][0]['content'],
            gold_answer=gold, provenance='synthetic authorized reference conversation')]
    if indices is not None:
        messages = [r['history'][i] for i in indices] + [dict(role='user', content=question)]
        r['generator_history_evidence'] = dict(kind='recorded_chat_messages',
            target_fingerprint=target_fingerprint(r), messages=messages,
            recorded_messages_sha256=digest(messages), history_indices=indices)
    return r


def resolved(c, evidence=None, need=None, status='resolved'):
    return normalize_resolution(dict(status=status, information_need=need or c['original_question'],
        evidence=evidence or [], constraints=[], corrections=[], unresolved_terms=[],
        reason='Synthetic intent judgment, not independent semantic validation.',
        uncertainty=None if status == 'resolved' else 'Multiple possible referents.'), c)


class ConversationEfficiencyTests(unittest.TestCase):
    def setUp(self):
        for target, name in [(socket.socket, 'connect'), (socket, 'create_connection')]:
            block = patch.object(target, name, side_effect=AssertionError('Offline tests only'))
            block.start(); self.addCleanup(block.stop)

    def test_standalone_first_turn_needs_no_resolution_request(self):
        r = fixture(gold=None); r.update(turn=1, history=[])
        c = build_mtrag_case_input(r)
        result, audit = resolve_information_need(None, c)
        self.assertEqual(result['status'], 'resolved'); self.assertEqual(audit, [])
        self.assertEqual(c['conversation_context']['history_mode']['generation'], 'question_only')

    def test_previous_question_can_resolve_pronoun_with_verified_exposure(self):
        c = build_mtrag_case_input(fixture(indices=[0]))
        result = resolved(c, [dict(history_ref='h0')], 'When did Honecker resign?')
        actual = interpretation_diagnostics(c, result)['actual_input_interpretations']
        self.assertEqual(actual['generation']['status'], 'resolved')
        self.assertEqual(actual['retrieval']['status'], 'unknown')

    def test_reference_only_pronoun_resolves_intent_but_not_generator_context(self):
        c = build_mtrag_case_input(fixture(indices=[0]))
        result = resolved(c, [dict(reference_ref='r1')], 'When did Egon Krenz resign?')
        self.assertEqual(result['status'], 'resolved'); self.assertEqual(result['evidence'][0]['quote'], 'Egon Krenz.')
        actual = interpretation_diagnostics(c, result)['actual_input_interpretations']['generation']
        self.assertTrue(actual['required_context_missing']); self.assertIsNone(actual['information_need'])
        self.assertNotIn('Egon Krenz.', json.dumps(catalog(c, 'H')))

    def test_unknown_exposure_cannot_confirm_missing_history(self):
        c = build_mtrag_case_input(fixture())
        result = resolved(c, [dict(reference_ref='r1')], 'When did Egon Krenz resign?')
        diagnostic = cross_turn_diagnostics(c, result)
        self.assertIsNone(diagnostic['required_context_missing'])
        self.assertEqual(diagnostic['history_mode']['generation'], 'unknown')

    def test_elliptical_followup_preserves_original(self):
        c = build_mtrag_case_input(fixture(question='And his successor?', indices=[0]))
        raw = c['original_question']
        result = resolved(c, [dict(history_ref='h0')], 'Who succeeded Erich Honecker?')
        self.assertEqual(c['original_question'], raw)
        self.assertEqual(result['status'], 'resolved')

    def test_ambiguous_reference_does_not_fabricate_actual_interpretation(self):
        c = build_mtrag_case_input(fixture(indices=[0, 1]))
        result = resolved(c, status='ambiguous')
        self.assertIsNone(interpretation_diagnostics(c, result)['actual_input_interpretations']['generation']['information_need'])

    def test_comparison_may_reference_both_answer_origins_without_promoting_gold(self):
        c = build_mtrag_case_input(fixture(question='How does that compare?', indices=[0, 1]))
        result = resolved(c, [dict(history_ref='h1'), dict(reference_ref='r1')], 'Compare the two named successors.')
        self.assertEqual({e['role'] for e in result['evidence']}, {'assistant', 'reference'})
        self.assertFalse(any(e['source'] == 'reference_history' for e in catalog(c, 'H').values()))

    def test_topic_shift_keeps_current_question_without_history_dependency(self):
        c = build_mtrag_case_input(fixture(question='What is photosynthesis?', indices=[0]))
        result = resolved(c)
        self.assertFalse(cross_turn_diagnostics(c, result)['context_dependency'])

    def test_corrections_require_user_spans(self):
        c = build_mtrag_case_input(fixture(indices=[0, 1]))
        raw = dict(status='resolved', information_need=c['original_question'], evidence=[], constraints=[],
            corrections=[dict(text='Correction', history_ref='h1')], reason='Synthetic', uncertainty=None)
        self.assertEqual(normalize_resolution(raw, c)['status'], 'incomplete')

    def test_partial_and_missing_history_keep_resolution_incomplete(self):
        for history in [None, [dict(role='user', content='Earlier question')]]:
            r = fixture(gold=None); r['history'] = history
            c = build_mtrag_case_input(r)
            result = resolved(c)
            self.assertEqual(result['status'], 'incomplete')
            self.assertEqual(c['conversation_context']['history_mode']['generation'], 'unknown')

    def test_exposed_incorrect_answer_can_only_be_possible_propagation(self):
        r = fixture(indices=[0, 1]); r['answer'] = 'Walter Ulbricht.'
        r['generator_history_evidence']['target_fingerprint'] = target_fingerprint(r)
        c = build_mtrag_case_input(r)
        source = {'claims': [dict(source_matches=[dict(ref='H:history_assistant_1', quote='Walter Ulbricht.')])]}
        diagnostic = cross_turn_diagnostics(c, resolved(c), source)
        self.assertEqual(diagnostic['error_propagation'], 'possible')
        self.assertFalse(diagnostic['causal_origin_established'])
        self.assertIsNone(diagnostic['possible_origin_turn'])
        self.assertEqual(diagnostic['possible_origin_turns'], [1])

    def test_unexposed_incorrect_answer_cannot_propagate(self):
        c = build_mtrag_case_input(fixture(indices=[0]))
        source = {'claims': [dict(source_matches=[dict(ref='H:history_assistant_1', quote='Walter Ulbricht.')])]}
        self.assertEqual(cross_turn_diagnostics(c, resolved(c), source)['error_propagation'], 'not_applicable')

    def test_repetition_without_exposure_does_not_confirm_propagation(self):
        r = fixture(); r['answer'] = 'Walter Ulbricht.'
        c = build_mtrag_case_input(r)
        self.assertEqual(cross_turn_diagnostics(c, resolved(c))['error_propagation'], 'unknown')

    def test_correct_previous_answer_does_not_imply_current_answer_is_correct(self):
        c = build_mtrag_case_input(fixture(assistant='Egon Krenz.', indices=[0, 1]))
        diagnostic = cross_turn_diagnostics(c, resolved(c))
        self.assertEqual(diagnostic['error_propagation'], 'not_detected')
        self.assertNotIn('supported_failures', diagnostic)

    def test_all_history_modes_are_typed_and_reference_exposure_is_explicit(self):
        r = fixture(assistant='Egon Krenz.', indices=[0, 1])
        r['history_answer_origins'] = {'1': 'reference_answer'}
        c = build_mtrag_case_input(r); validate_mtrag_case(c)
        self.assertEqual(c['conversation_context']['history_mode']['generation'], 'reference_qa')
        self.assertIn('mixed', MODES)
        self.assertEqual(build_mtrag_case_input(fixture(indices=[1]))['conversation_context']['history_mode']['generation'], 'mixed')

    def test_retrieval_and_generation_exposure_can_differ(self):
        r = fixture(indices=[0, 1])
        r['retrieval_history_evidence'] = copy.deepcopy(r['generator_history_evidence'])
        proof = r['retrieval_history_evidence']; proof['history_indices'] = [0]
        proof['stage'] = 'retrieval'
        proof['messages'] = [r['history'][0], dict(role='user', content=r['question'])]
        proof['recorded_messages_sha256'] = digest(proof['messages'])
        c = build_mtrag_case_input(r); validate_mtrag_case(c)
        self.assertEqual(c['conversation_context']['history_mode'], dict(retrieval='question_only', generation='generated_qa'))

    def test_generator_proof_cannot_be_reinterpreted_as_retrieval_exposure(self):
        r = fixture(indices=[0])
        r['retrieval_history_evidence'] = copy.deepcopy(r['generator_history_evidence'])
        with self.assertRaisesRegex(ValueError, 'retrieval-stage'):
            build_mtrag_case_input(r)

    def test_reference_content_in_exposed_history_has_a_separate_actual_origin(self):
        c = build_mtrag_case_input(fixture(assistant='Egon Krenz.', indices=[0, 1]))
        result = resolved(c, [dict(reference_ref='r1')], 'When did Egon Krenz resign?')
        actual = interpretation_diagnostics(c, result)['actual_input_interpretations']['generation']
        self.assertFalse(actual['required_context_missing'])
        self.assertEqual(actual['matching_actual_origins'][0]['actual_record_id'], 'history_assistant_1')
        self.assertNotIn('reference_history', {e['source'] for e in catalog(c, 'H').values()})

    def test_reference_substring_in_a_negated_answer_cannot_establish_actual_intent(self):
        c = build_mtrag_case_input(fixture(assistant='It was not Egon Krenz.', indices=[0, 1]))
        result = resolved(c, [dict(reference_ref='r1')], 'When did Egon Krenz resign?')
        actual = interpretation_diagnostics(c, result)['actual_input_interpretations']['generation']
        self.assertTrue(actual['required_context_missing'])
        self.assertEqual(actual['matching_actual_origins'], [])

    def test_reference_provenance_and_target_boundary_are_required(self):
        for change in [dict(turn_id=2), dict(turn_id=3), dict(question='Other execution'), dict(provenance='')]:
            r = fixture(); r['reference_history'][0].update(change)
            with self.assertRaises(ValueError): build_mtrag_case_input(r)

    def test_reference_citations_cannot_be_forged_or_user_constraints(self):
        c = build_mtrag_case_input(fixture(indices=[0]))
        for evidence in [dict(reference_ref='r100'), dict(reference_ref='r1', quote='Forged')]:
            self.assertEqual(resolved(c, [evidence], 'Expanded question')['status'], 'incomplete')
        raw = dict(status='resolved', information_need=c['original_question'], evidence=[],
            constraints=[dict(text='Invented constraint', reference_ref='r1')], corrections=[],
            reason='Synthetic', uncertainty=None)
        self.assertEqual(normalize_resolution(raw, c)['status'], 'incomplete')

    def test_previous_documents_and_future_collections_are_not_loaded(self):
        r = fixture()
        r['previous_turns'] = [dict(retrieved_documents=[dict(text='SECRET_OLD_DOC')])]
        r['future_turns'] = [dict(text='SECRET_FUTURE_DOC')]
        r['reference_history'][0]['gold_documents'] = [dict(text='SECRET_OLD_GOLD_DOC')]
        c = build_mtrag_case_input(r)
        self.assertNotIn('SECRET', json.dumps(c))
        self.assertEqual(len(c['retrieved_candidates']), 20)
        self.assertEqual(len(c['generation_context']), 5)

    def test_rank17_and_distributed_support_survive_lossless_pooling(self):
        c = build_mtrag_case_input(row())
        c['retrieved_candidates'][16]['text'] = 'Rank seventeen relevant first component. ' * 10
        c['retrieved_candidates'][18]['text'] = 'Rank nineteen relevant second component. ' * 10
        values = dict(catalog=catalog(c, 'IRG'), records=c['retrieved_candidates'])
        prompt = 'Inspect all records.\n' + json.dumps(values)
        packed, report = compact_document_prompt(prompt)
        self.assertTrue(report['applied'])
        self.assertEqual(restore_document_segments(packed), [values])
        self.assertEqual(restore_document_segments(packed)[0]['records'][16]['retrieval_rank'], 17)

    def test_incomplete_retrieval_does_not_establish_absence(self):
        c = build_mtrag_case_input(row()); c['retrieved_candidates'] = c['retrieved_candidates'][:3]
        c['trace_status']['retrieved_candidates'] = 'partial'
        facts = dict(status='completed', validation_errors=[], facts=[dict(fact_id='f',
            requirement='Missing fact', source_status='supported', supporting_text='Not in candidates', evidence=[])])
        traced = normalize_trace(dict(traces=[dict(fact_id='f', **{stage: dict(status='missing', reason='Not found', matches=[])
            for stage in ['indexed', 'retrieval', 'generator']})]), c, facts)
        self.assertEqual(traced['facts'][0]['retrieval']['status'], 'unknown')
        self.assertEqual(retrieval_from_trace(c, facts, traced)['e4_status'], 'unknown')

    def test_current_reused_historical_document_remains_current_evidence(self):
        r = row(); r['selected_passages'][0]['metadata'] = {'originally_retrieved_turn': 1}
        c = build_mtrag_case_input(r)
        self.assertEqual(c['generation_context'][0]['metadata']['originally_retrieved_turn'], 1)
        self.assertIn('G:profit', catalog(c, 'G'))

    def test_dedup_does_not_merge_ids_membership_or_provenance(self):
        text = 'Same body across two independently recorded documents. ' * 20
        values = [dict(source='retrieved_candidates', item_id='a', quote=text, rank=17, doc_id='A'),
                  dict(source='generation_context', item_id='b', quote=text, rank=1, doc_id='B')]
        packed, report = compact_document_prompt(json.dumps(values))
        self.assertTrue(report['applied']); self.assertEqual(restore_document_segments(packed), [values])
        self.assertEqual(report['repeated_document_bodies'], 1)

    def test_distinct_texts_are_never_deduplicated_by_similarity_or_rank(self):
        values = [dict(source='generation_context', item_id='a', quote='Very similar passage. ' * 20),
                  dict(source='generation_context', item_id='b', quote='Very similar passage! ' * 20)]
        original = json.dumps(values)
        packed, report = compact_document_prompt(original)
        self.assertFalse(report['applied']); self.assertEqual(packed, original)

    def test_no_effect_on_small_prompts_and_literal_table_keys(self):
        for original in ['Instruction with {invalid JSON}', 'Plain text', '{"quote_text_ref":"already reserved"}']:
            self.assertEqual(compact_document_prompt(original)[0], original)

    def test_pooling_does_not_mutate_case_or_citations(self):
        c = build_mtrag_case_input(row()); before = copy.deepcopy(c)
        refs = catalog(c, 'IRG')
        compact_document_prompt(json.dumps(dict(catalog=refs, again=refs)))
        self.assertEqual(c, before)
        self.assertTrue(all(check_citation(e, c) is None for e in refs.values()))
        self.assertEqual(reranking_document_metrics(c), reranking_document_metrics(before))

    def test_context_packet_tampering_is_rejected(self):
        c = build_mtrag_case_input(fixture())
        c['conversation_context']['history_mode']['generation'] = 'generated_qa'
        with self.assertRaisesRegex(ValueError, 'projection'): validate_mtrag_case(c)

    def test_legacy_prepared_inputs_and_saved_turns_still_load(self):
        c = build_mtrag_case_input(row()); c.pop('conversation_context')
        validate_mtrag_case(c)
        self.assertEqual(ConversationTurn.from_case_input(c).to_case_input(), c)

    def test_single_turn_prompt_is_byte_identical(self):
        c = build_mtrag_case_input(fixture())
        self.assertEqual(append_multiturn_context('EXACT original\n', c), 'EXACT original\n')

    def test_b0_b1_b2_share_base_evidence_and_never_add_qg_calls(self):
        from ..pipeline.classifier import FailureClassifier
        from ..evidence.availability import evidence_availability_map
        c = build_mtrag_case_input(row()); requests = []
        for method in ['b0', 'b1', 'b2']:
            runner = OfflineRunner(c)
            classifier = FailureClassifier(runner, method=method)
            requests.append(classifier.prompt_constructor.construct_prompt(c, evidence_availability_map(c)))
            self.assertEqual(runner.requests, [])
        self.assertEqual(requests[0], requests[1]); self.assertEqual(requests[1], requests[2])
        # The maintained MT engine is b0-only. Do not enable a new intervention.
        runner = OfflineRunner(c)
        result, audit = StagedFailureClassifier(runner, multiturn=True, max_passes=1).classify(c)
        self.assertIn('cross_turn_diagnostics', result)
        for method in ['b1', 'b2']:
            with self.assertRaisesRegex(ValueError, 'supports b0'):
                StagedFailureClassifier(runner, multiturn=True, method=method)

    def test_reference_context_cannot_enter_gold_blind_qg_inputs(self):
        from question_generation.b2_dynamic_method.early_version.dynamic_followup_q import build_prompt
        c = build_mtrag_case_input(fixture(gold='SECRET_REFERENCE_ANSWER'))
        blind = build_prompt(c['conversation_history'], c['original_question'], c['original_rag_answer'], [])
        self.assertNotIn('SECRET_REFERENCE_ANSWER', blind)
        c['_classification_context'] = dict(enabled=True, resolution=resolved(c))
        self.assertIn('SECRET_REFERENCE_ANSWER', append_multiturn_context('Classifier only', c))

    def test_resolver_uses_existing_call_with_reference_selectors(self):
        c = build_mtrag_case_input(fixture())
        raw = dict(status='resolved', information_need='When did Egon Krenz resign?', evidence=[dict(reference_ref='r1')],
            constraints=[], corrections=[], unresolved_terms=[], ambiguity_basis=None, reason='Prior reference identifies him.', uncertainty=None)
        runner = Replies([raw])
        result, audit = resolve_information_need(runner, c, 1)
        self.assertEqual(result['status'], 'resolved'); self.assertEqual(len(runner.requests), 1)
        self.assertIn('reference_ref', runner.requests[0]['prompt'])
        self.assertNotIn('gold_answer', {v['source'] for v in catalog(c, 'H').values()})

    def test_pooling_is_active_only_for_multiturn_transport_and_keeps_schema(self):
        from .test_prompt_budget import PromptBudgetTests
        text = 'Complete source passage, including its relevant late sentence. ' * 30
        prompt = json.dumps(dict(records=[dict(source='retrieved_candidates', item_id='one', quote=text),
            dict(source='generation_context', item_id='one', quote=text)]))
        schema = dict(name='fixture', schema=dict(type='object', properties=dict(value=dict(type='integer'))))
        with tempfile.TemporaryDirectory() as directory:
            runner = PromptBudgetTests().runner(directory, multiturn=True)
            runner.history_evidence_fingerprint = 'synthetic-execution-context'
            result = runner.ask_json(stage='staged_fact_trace_fixture', prompt=prompt,
                validator=lambda v: v == {'value': 1}, max_completion_tokens=100, response_schema=schema)
            sent = runner.client.chat.completions.create.call_args.kwargs
            self.assertEqual(restore_document_segments(sent['messages'][-1]['content']),
                             [value for start, end, value in json_segments(prompt)])
            self.assertEqual(sent['response_format']['json_schema'], schema)
            self.assertTrue(runner.document_prompt_checks[0]['applied'])
            self.assertEqual(result['parsed'], {'value': 1})
            runner.client.close()
        with tempfile.TemporaryDirectory() as directory:
            runner = PromptBudgetTests().runner(directory, multiturn=True)
            runner.ask_json(stage='other_workflow', prompt=prompt, validator=lambda v: True, max_completion_tokens=100)
            self.assertEqual(runner.client.chat.completions.create.call_args.kwargs['messages'][-1]['content'], prompt)
            runner.client.close()

    def test_missing_context_metadata_does_not_assign_new_failure_labels(self):
        c = build_mtrag_case_input(fixture(indices=[0]))
        diagnostic = cross_turn_diagnostics(c, resolved(c, [dict(reference_ref='r1')], 'When did Krenz resign?'))
        self.assertTrue(diagnostic['required_context_missing'])
        self.assertFalse(any(key.startswith('E') for key in diagnostic))

    def test_diagnostic_traces_cannot_overwrite_original_evidence(self):
        r = fixture(); r['diagnostic_history'] = [dict(retrieved_documents=[dict(text='DIAGNOSTIC_TRACE')])]
        c = build_mtrag_case_input(r)
        self.assertNotIn('DIAGNOSTIC_TRACE', json.dumps(c))
        self.assertEqual(c['retrieved_candidates'], build_mtrag_case_input(fixture())['retrieved_candidates'])


if __name__ == '__main__':
    unittest.main()
