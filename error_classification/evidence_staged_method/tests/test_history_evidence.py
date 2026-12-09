"""Exposure, factual grounding, numerical premises and unchanged-policy regressions."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..data.multiturn import build_mtrag_case_input, validate_mtrag_case, load_mtrag_cases
from ..data.prepare_history_pilot import first_conversations
from ..evidence.history_evidence import (digest, target_fingerprint, usable_support, guard_generation,
    prompt_metadata, support_present)
from ..evidence.fact_map import catalog, normalize_trace, retrieval_from_trace
from ..evidence.answer_provenance import normalize_answer_sources, generator_passages
from ..evidence.generation_claims import findings_from_claims
from ..evidence.conversation_scope import append_multiturn_context
from ..answerability.generator_input import finalize_assessment
from ..answerability.assessor import gold_answerability
from ..validation.validator import reranking_document_metrics, check_citation
from ..api.multiturn_runner import load_recovery_cache
from tests.test_multiturn_classification import row, CASH
from tests import test_mtrag_reliability as reliability_tests
from tests import test_multiturn_classification as integration_tests

FACT = 'Revenue was 80 million dollars.'


def record(exposure='exposed', grounding='unverified', role='assistant'):
    r = row()
    i = 1 if role == 'assistant' else 0
    r['history'][i]['content'] = FACT
    r.pop('conversation')
    r['indexed_reference_chunks'] = [{'id': 'independent', 'text': FACT}]
    if exposure != 'unknown':
        indices = [0, 1] if exposure == 'exposed' else [0]
        if role == 'user' and exposure == 'not_exposed':
            indices = []
        messages = [r['history'][j] for j in indices] + [{'role': 'user', 'content': r['question']}]
        r['generator_history_evidence'] = dict(kind='recorded_chat_messages',
            target_fingerprint=target_fingerprint(r), messages=messages,
            recorded_messages_sha256=digest(messages), history_indices=indices)
    if grounding != 'unverified':
        r['history_grounding'] = [{'message_index': i, 'quote': FACT, 'status': grounding,
            'reviewed_by': 'offline annotation fixture', 'reason': 'Explicit independent support relationship fixture.',
            'evidence': [{'source': 'indexed_chunks', 'item_id': 'independent', 'quote': FACT,
                          'observation': 'Actual independently recorded source, not dialogue.'}]}]
        if grounding == 'contradicted':
            r['indexed_reference_chunks'][0]['text'] = 'Revenue was 90 million dollars.'
            r['history_grounding'][0]['evidence'][0]['quote'] = r['indexed_reference_chunks'][0]['text']
    return r


def citation(case, role='assistant'):
    ref = f'H:history_{role}_{1 if role == "assistant" else 0}'
    return dict(catalog(case, 'H')[ref], quote=FACT)


def facts():
    return dict(status='completed', validation_errors=[], facts=[dict(fact_id='revenue',
        requirement='Revenue amount', source_status='supported', supporting_text=FACT,
        evidence=[dict(source='indexed_chunks', item_id='independent', quote=FACT,
                       observation='Recorded indexed support')], reason='Essential requested amount.')])


def trace(case):
    return normalize_trace({'traces': [dict(fact_id='revenue', **{s: dict(status='missing',
        reason='Complete saved stage lacks revenue.', matches=[]) for s in ('indexed', 'retrieval', 'generator')})]}, case, facts())


class ExposureTests(unittest.TestCase):
    def test_verified_assistant_origin_enters_catalog(self):
        c = build_mtrag_case_input(record()); validate_mtrag_case(c)
        self.assertEqual(c['conversation_history'][1]['content'], FACT)
        self.assertIn('H:history_assistant_1', catalog(c, 'H'))
        self.assertIsNone(check_citation(citation(c), c))
        self.assertFalse(usable_support(c, citation(c)))

    def test_unexposed_and_unknown_assistant_are_excluded(self):
        for status in ('not_exposed', 'unknown'):
            with self.subTest(status=status):
                c = build_mtrag_case_input(record(status)); validate_mtrag_case(c)
                self.assertNotIn('H:history_assistant_1', catalog(c, 'H'))
                self.assertEqual(c['history_evidence']['messages'][1]['exposure'], status)
                self.assertIn(FACT, json.dumps(c['conversation_history']))

    def test_prepared_history_never_establishes_user_exposure(self):
        c = build_mtrag_case_input(record('unknown'))
        self.assertEqual(c['generation_history'], [])
        self.assertEqual(c['history_evidence']['counts']['unknown'], 2)
        self.assertFalse(c['trace_status']['generation_history'].startswith('complete'))

    def test_bad_hash_and_execution_binding_rejected(self):
        for field in ('recorded_messages_sha256', 'target_fingerprint'):
            r = record(); r['generator_history_evidence'][field] = 'bad'
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_mtrag_case_input(r)

    def test_malformed_recorded_messages_are_rejected(self):
        for messages in ([{}], ['invalid'], [{'role': 'system', 'content': 'No target'}]):
            r = record(); r['generator_history_evidence'].update(messages=messages,
                recorded_messages_sha256=digest(messages))
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                build_mtrag_case_input(r)

    def test_changes_to_history_or_original_execution_invalidate_proof(self):
        for change in ('answer', 'question', 'history', 'selected_passages'):
            r = record()
            if change == 'history': r[change][1]['content'] += ' changed'
            elif change == 'selected_passages':
                r[change][0]['text'] += ' changed'; r['contexts'][0] += ' changed'
                r['retrieved_documents'][0]['text'] += ' changed'
            else: r[change] += ' changed'
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_mtrag_case_input(r)

    def test_future_exposure_and_grounding_are_rejected(self):
        r = record(); r['generator_history_evidence']['history_indices'].append(2)
        with self.assertRaises(ValueError): build_mtrag_case_input(r)
        r = record(); r['history_grounding'] = [dict(message_index=2, quote='future', status='unverified')]
        with self.assertRaises(ValueError): build_mtrag_case_input(r)

    def test_projection_tampering_cannot_promote_assistant(self):
        c = build_mtrag_case_input(record('not_exposed'))
        c['generation_history'].append(copy.deepcopy(c['history_evidence']['messages'][1]))
        with self.assertRaises(ValueError): validate_mtrag_case(c)

    def test_independently_supported_history_and_links_preserved(self):
        c = build_mtrag_case_input(record(grounding='supported')); validate_mtrag_case(c)
        self.assertTrue(usable_support(c, citation(c)))
        self.assertEqual(citation(c)['history_metadata']['grounding_claims'][0]['evidence'][0]['item_id'], 'independent')

    def test_contradicted_history_is_origin_not_usable_truth(self):
        r = record(grounding='contradicted')
        r['indexed_reference_chunks'][0]['text'] = 'Revenue was 90 million dollars.'
        r['history_grounding'][0]['evidence'][0]['quote'] = r['indexed_reference_chunks'][0]['text']
        c = build_mtrag_case_input(r)
        self.assertIn('H:history_assistant_1', catalog(c, 'H'))
        self.assertFalse(usable_support(c, citation(c)))

    def test_grounding_cannot_cite_itself_or_an_invented_source(self):
        for source in ('conversation_history', 'generation_history', 'gold_answer', 'indexed_chunks'):
            r = record(grounding='supported'); r['history_grounding'][0]['evidence'][0].update(source=source, item_id='missing')
            with self.subTest(source=source), self.assertRaises(ValueError): build_mtrag_case_input(r)

    def test_user_premise_is_explicit_and_not_independent_world_truth(self):
        r = record(role='user'); c = build_mtrag_case_input(r)
        self.assertFalse(usable_support(c, citation(c, 'user')))
        r['history_grounding'] = [dict(message_index=0, quote=FACT, status='unverified', use='task_premise')]
        c = build_mtrag_case_input(r)
        self.assertTrue(usable_support(c, citation(c, 'user')))
        self.assertEqual(c['generation_history'][0]['grounding_status'], 'unverified')

    def test_assistant_value_can_be_explicitly_authorized_as_conditional_premise(self):
        r = record()
        r['question'] = 'Assume your earlier revenue of 80 million dollars; add 20 million. What is the total?'
        r['generator_history_evidence']['messages'][-1]['content'] = r['question']
        r['generator_history_evidence']['recorded_messages_sha256'] = digest(r['generator_history_evidence']['messages'])
        r['generator_history_evidence']['target_fingerprint'] = target_fingerprint(r)
        r['history_grounding'] = [dict(message_index=1, quote=FACT, status='unverified', use='task_premise',
            reviewed_by='offline premise review', reason='The user explicitly asks to assume this value.',
            premise_authorization=dict(source='original_question', item_id=None,
                quote=r['question'], observation='Explicit conditional calculation premise'))]
        c = build_mtrag_case_input(r)
        self.assertTrue(usable_support(c, citation(c)))
        check = {'checks': {'E16': dict(status='defect', evidence=[citation(c)],
            reason='80 + 20 = 100; a result of 110 would be an arithmetic error under the stated premise.')}}
        guard_generation(check, c)
        self.assertEqual(check['checks']['E16']['status'], 'defect')
        self.assertEqual(c['generation_history'][1]['grounding_claims'][0]['status'], 'unverified')
        del r['history_grounding'][0]['premise_authorization']
        with self.assertRaises(ValueError): build_mtrag_case_input(r)

    def test_source_mapping_separates_origin_from_truth(self):
        c = build_mtrag_case_input(record()); c['original_rag_answer'] = FACT
        raw = dict(reason='Trace the original statement.', claims=[dict(claim_id='a', claim=FACT,
            answer_quote=FACT, occurrence=0, source_status='matched',
            source_matches=[dict(ref='H:history_assistant_1', quote=FACT)], contradicting_matches=[],
            inspected_refs=list(catalog(c, 'GH')), reason='Exact exposed historical origin.')])
        result = normalize_answer_sources(raw, c)
        self.assertEqual(result['validation_errors'], [])
        self.assertEqual(result['claims'][0]['source_evidence_categories'][0]['history']['role'], 'assistant')
        self.assertTrue(any(p.get('history_metadata') for p in generator_passages(c).values()))

    def test_trace_requires_grounded_fact_not_only_historical_occurrence(self):
        for status, expected in [('unverified', 'unknown'), ('supported', 'present'), ('contradicted', 'unknown')]:
            c = build_mtrag_case_input(record(grounding=status)); t = trace(c)
            self.assertEqual(t['facts'][0]['generator']['status'], expected)
            self.assertEqual(t['facts'][0]['history_coverage']['current_retrieval'], 'missing')
            self.assertEqual(t['facts'][0]['history_coverage']['history_matches'][0]['exposure'], 'exposed')

    def test_missing_history_operand_does_not_establish_sufficiency(self):
        for exposure in ('not_exposed', 'unknown'):
            c = build_mtrag_case_input(record(exposure)); t = trace(c)
            self.assertNotEqual(t['facts'][0]['generator']['status'], 'present')

    def test_e10_repeated_exposed_unverified_claim_is_not_sourceless(self):
        c = build_mtrag_case_input(record()); c['original_rag_answer'] = FACT
        raw = dict(claims=[dict(answer_quote=FACT, relation='unsupported', fact_ids=['revenue'],
            reason='Alleged new claim.', source_matches=[], mismatch=None)], omissions=[])
        found, errors, _, _ = findings_from_claims(raw, c, facts(), trace(c))
        self.assertFalse(any(f['code'] == 'E10' for f in found)); self.assertTrue(errors)

    def test_e13_e14_unverified_vs_supported_history(self):
        for grounding in ('unverified', 'supported', 'contradicted'):
            for relation, code in [('misapplied', 'E13'), ('off_question', 'E14')]:
                c = build_mtrag_case_input(record(grounding=grounding))
                raw = dict(claims=[dict(answer_quote=c['original_rag_answer'], relation=relation,
                    fact_ids=['revenue'], reason='Concrete binding mismatch or different need.',
                    source_matches=[dict(ref='H:history_assistant_1', quote=FACT)],
                    mismatch='Revenue applied as cash flow.' if relation == 'misapplied' else None,
                    question_mismatch='Revenue answered instead of cash flow.')], omissions=[])
                found, errors, _, _ = findings_from_claims(raw, c, facts(), trace(c))
                self.assertEqual(errors, [])
                self.assertEqual([f['code'] for f in found], [code] if grounding == 'supported' else [])

    def test_e12_requires_usable_available_history(self):
        for exposure, grounding, expected in [('exposed', 'supported', ['E12']),
                ('exposed', 'unverified', []), ('not_exposed', 'supported', []), ('unknown', 'supported', [])]:
            r = record(exposure, grounding)
            r.update(question='What are cash flow and revenue?', answer=CASH)
            if r.get('generator_history_evidence'):
                proof = r['generator_history_evidence']
                proof['messages'][-1]['content'] = r['question']
                proof['recorded_messages_sha256'] = digest(proof['messages'])
                proof['target_fingerprint'] = target_fingerprint(r)
            c = build_mtrag_case_input(r)
            f = facts()
            f['facts'].append(dict(fact_id='cash', requirement='Cash flow amount', supporting_text=CASH,
                                  source_status='supported', evidence=[], reason='Explicitly requested amount'))
            t = trace(c)
            t['facts'].append({'fact_id': 'cash', 'generator': {'status': 'present', 'evidence': [catalog(c, 'G')['G:cash']]}})
            answered_part = dict(answer_quote=c['original_rag_answer'], relation='supported', fact_ids=['cash'],
                reason='A separate requested cash-flow part was correctly answered.',
                question_relation='answers_request', source_matches=[dict(ref='G:cash', quote=CASH)])
            found, _, _, _ = findings_from_claims(dict(claims=[answered_part], omissions=[dict(fact_id='revenue',
                reason='An essential supplied amount was omitted.', essentiality='explicit_request',
                essential_reason='The user requested this aspect.', request_quote=c['original_question'],
                request_message_index=None)]), c, f, t)
            self.assertEqual([f['code'] for f in found], expected)

    def test_e15_e16_require_actual_quoted_operands_and_grounding(self):
        for grounding in ('supported', 'unverified', 'contradicted'):
            c = build_mtrag_case_input(record(grounding=grounding))
            assessment = {'checks': {code: dict(status='defect', evidence=[citation(c)],
                reason='Explicit calculation or ordering error.') for code in ('E15', 'E16')}}
            guard_generation(assessment, c)
            self.assertEqual({x['status'] for x in assessment['checks'].values()},
                {'defect'} if grounding == 'supported' else {'unknown'})

    def test_current_selected_evidence_can_contradict_history(self):
        r = record(grounding='contradicted')
        counter = 'Revenue was 90 million dollars.'
        for field in ('selected_passages', 'retrieved_documents'):
            r[field][1]['text'] = counter
        r['contexts'][1] = counter
        r['generator_history_evidence']['target_fingerprint'] = target_fingerprint(r)
        c = build_mtrag_case_input(r)
        e = dict(catalog(c, 'G')['G:cash'], quote=counter)
        self.assertTrue(support_present(c, [e]))
        self.assertFalse(support_present(c, [citation(c)]))
        c['original_rag_answer'] = FACT
        mapped = normalize_answer_sources({'claims': [dict(claim_id='a', claim=FACT, answer_quote=FACT,
            occurrence=0, source_status='contradicted', source_matches=[dict(ref='H:history_assistant_1', quote=FACT)],
            contradicting_matches=[dict(ref='G:cash', quote=counter)], inspected_refs=list(catalog(c, 'GH')),
            reason='Historical origin says 80; current supplied evidence says 90.')], 'reason': 'Separate origin from contradiction.'}, c)
        self.assertEqual(mapped['validation_errors'], [])
        self.assertEqual(mapped['claims'][0]['contradicting_matches'][0]['ref'], 'G:cash')

    def test_unverified_history_cannot_establish_answerable(self):
        c = build_mtrag_case_input(record())
        r = dict(requirements=[dict(requirement='Requested revenue', reason='Only historical origin available.',
            answerability='answerable', response_behavior='answered', acknowledged_limitation=False,
            answer_assertion=c['original_rag_answer'], limitation_quote=None,
            evidence=[citation(c), dict(source='original_rag_answer', item_id=None,
                quote=c['original_rag_answer'], observation='Target answer')])])
        self.assertEqual(finalize_assessment(r, c)['answerability'], 'unknown')

    def test_e4_and_reranking_are_independent_of_history_exposure(self):
        values = []
        for exposure in ('exposed', 'not_exposed', 'unknown'):
            c = build_mtrag_case_input(record(exposure, 'supported'))
            values.append((retrieval_from_trace(c, facts(), trace(c))['e4_status'], reranking_document_metrics(c)))
        self.assertEqual(values[0], values[1]); self.assertEqual(values[1], values[2])
        self.assertEqual(values[0][0], 'failure')

    def test_e9_gold_policy_is_not_broadened_to_missing_history(self):
        for exposure in ('exposed', 'not_exposed', 'unknown'):
            c = build_mtrag_case_input(record(exposure))
            self.assertEqual(gold_answerability(c['gold_answer']), 'answerable')
            c['gold_answer'] = 'Unable to answer.'
            self.assertEqual(gold_answerability(c['gold_answer']), 'unanswerable')

    def test_single_turn_helpers_and_prompt_are_unchanged(self):
        c = {'generation_history': [{'id': 'legacy', 'text': FACT}]}
        result = {'checks': {'E16': dict(status='defect', evidence=[])}}
        original = copy.deepcopy(result); guard_generation(result, c)
        self.assertEqual(result, original)
        self.assertEqual(append_multiturn_context('legacy prompt', c), 'legacy prompt')
        self.assertIn('H:legacy', catalog(c, 'H'))

    def test_prompt_contains_exposure_and_grounding_without_duplicate_proofs(self):
        c = build_mtrag_case_input(record()); meta = prompt_metadata(c)
        self.assertEqual(meta['messages'][1]['exposure'], 'exposed')
        self.assertNotIn('messages_sha256', json.dumps(meta))
        self.assertNotIn('text', meta['messages'][1])

    def test_cache_hash_changes_with_exposure_and_grounding(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = reliability_tests.CheckpointAndRecoveryTests().configure(directory)
            keys = []
            for exposure, status in [('exposed', 'unverified'), ('exposed', 'supported'), ('not_exposed', 'supported')]:
                c = build_mtrag_case_input(record(exposure, status))
                runner.history_evidence_fingerprint = digest(c['history_evidence'])
                keys.append(runner.request_hash(stage='staged_fact_map_v2_0', prompt='unchanged', temperature=0, json_mode=True))
            self.assertEqual(len(set(keys)), 3)

    def test_recovery_rejects_changed_grounding(self):
        with tempfile.TemporaryDirectory() as directory:
            c = build_mtrag_case_input(record()); p = Path(directory)
            (p / 'classifier_inputs.json').write_text(json.dumps([c]))
            newer = build_mtrag_case_input(record(grounding='supported'))
            with self.assertRaisesRegex(ValueError, 'unchanged'): load_recovery_cache(p, [newer])

    def test_conversation_selection_groups_repeated_ids_without_new_targets(self):
        rows = [dict(id='a', case_id='a1'), dict(id='a', case_id='a2'), dict(id='b', case_id='b1'), dict(id='c', case_id='c1')]
        groups = first_conversations(rows, 2)
        self.assertEqual([x[0] for x in groups], ['a', 'b'])
        self.assertEqual([v['case_id'] for _, v in groups[0][1]], ['a1', 'a2'])

    def test_sidecar_cannot_replace_original_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'rows.json'; r = row(); p.write_text(json.dumps([r]))
            with self.assertRaisesRegex(ValueError, 'never execution replacements'):
                load_mtrag_cases(p, history_evidence={'cases': {r['case_id']: {'answer': 'replacement'}}})

    def test_real_vector_manifest_reconstructs_the_ten_saved_hashes(self):
        p = Path(__file__).resolve().parents[1] / 'pilots/history_vector10_20261124/conversation_manifest.json'
        if not p.exists(): self.skipTest('Workspace preparation artifact unavailable')
        manifest = json.loads(p.read_text())
        self.assertEqual((manifest['conversation_count'], manifest['case_count']), (10, 10))
        for conversation in manifest['conversations']:
            self.assertEqual(conversation['prepared_target_count'], 1)
            self.assertTrue(conversation['targets'][0]['prompt_hash_verified'])
            self.assertEqual(conversation['targets'][0]['history_exposure']['unknown'], 0)
        for case in json.loads(p.with_name('classifier_inputs.json').read_text()):
            validate_mtrag_case(case)

    def test_cross_turn_arithmetic_and_chronology_with_verified_user_premises(self):
        def adapt(r):
            r = copy.deepcopy(r)
            indices = [i for i, m in enumerate(r['history']) if m['role'] == 'user']
            messages = [r['history'][i] for i in indices] + [{'role': 'user', 'content': r['question']}]
            r['generator_history_evidence'] = dict(kind='recorded_chat_messages',
                target_fingerprint=target_fingerprint(r), messages=messages, history_indices=indices,
                recorded_messages_sha256=digest(messages))
            r['history_grounding'] = [dict(message_index=i, quote=r['history'][i]['content'],
                status='unverified', use='task_premise') for i in indices]
            return build_mtrag_case_input(r)
        with patch.object(integration_tests, 'build_mtrag_case_input', adapt):
            test = integration_tests.MultiTurnIntegrationTests(
                'test_cross_turn_numerical_and_chronological_findings_use_user_premises')
            test.test_cross_turn_numerical_and_chronological_findings_use_user_premises()


if __name__ == '__main__':
    unittest.main()
