"""Offline original-reference joins, boundary/exposure isolation and provenance."""
import contextlib
import copy
import hashlib
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..data.reference_history import recover_reference_history, project_json, ANSWER_FIELDS
from ..data.multiturn import build_mtrag_case_input, load_mtrag_cases, validate_mtrag_case
from ..evidence.history_evidence import target_fingerprint, digest
from ..evidence.fact_map import catalog
from ..validation.validator import reranking_document_metrics
from ..api.multiturn_runner import load_recovery_cache
from ..run_multiturn import main
from tests.test_multiturn_classification import row


def fixture():
    r = row(); r.pop('conversation')
    r.update(id='ref-conv', turn=3, dataset_turn='3', task_id='ref-conv<::>3',
             domain='clapnq', case_id='Vector:ref-conv#3', question='What about the final event?',
             answer='RECORDED_CURRENT_RAG', gold='REFERENCE_CURRENT_ONLY', input_metadata=dict(dataset='clapnq'))
    r['history'] = [dict(role='user', content='Who led the first event?'),
                    dict(role='assistant', content='RECORDED_RAG_A1'),
                    dict(role='user', content='What happened next?'),
                    dict(role='assistant', content='RECORDED_RAG_A2')]
    messages = [r['history'][i] for i in [0, 2]] + [dict(role='user', content=r['question'])]
    r['generator_history_evidence'] = dict(kind='recorded_chat_messages', messages=messages,
        recorded_messages_sha256=digest(messages), target_fingerprint=target_fingerprint(r), history_indices=[0, 2])
    questions = [r['history'][0]['content'], r['history'][2]['content'], r['question'], 'FUTURE_QUESTION']
    answers = ['REFERENCE_PREVIOUS_1', 'REFERENCE_PREVIOUS_2', 'REFERENCE_CURRENT_ONLY', 'REFERENCE_FUTURE_ONLY']
    records = []
    for n in range(1, 5):
        conversation = []
        for i in range(n):
            conversation.append(dict(speaker='user', text=questions[i]))
            if i < n - 1: conversation.append(dict(speaker='agent', text=answers[i]))
        records.append(dict(conversation_id=r['id'], task_id=r['id'] + '<::>' + str(n), turn=str(n),
            dataset='MT-RAG Authors (Internal)', Collection='mt-rag-clapnq-elser-512-100-20240503',
            input=conversation, targets=[dict(text=answers[n - 1])],
            contexts=[dict(document_id='PREVIOUS_GOLD_DOC', text='HISTORICAL_DOCUMENT_MUST_NOT_DECODE')]))
    return r, records


class ReferenceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(); self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for obj, attr in [(socket.socket, 'connect'), (socket, 'create_connection')]:
            blocker = patch.object(obj, attr, side_effect=AssertionError('Offline tests forbid network'))
            blocker.start(); self.addCleanup(blocker.stop)

    def source(self, records, name='reference.jsonl'):
        path = self.root / name
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        return path

    def recover(self, r, records, extra=None):
        paths = [self.source(records)]
        if extra is not None: paths.append(self.source(extra, 'RAG.jsonl'))
        return recover_reference_history([r], paths)[0]

    def test_successful_recovery_is_anchored_in_two_exports(self):
        r, records = fixture(); recovered = self.recover(r, records, copy.deepcopy(records))
        refs = recovered['reference_history']; audit = recovered['reference_history_recovery']
        self.assertEqual([p['turn_id'] for p in refs], [1, 2])
        self.assertEqual([p['gold_answer'] for p in refs], ['REFERENCE_PREVIOUS_1', 'REFERENCE_PREVIOUS_2'])
        self.assertEqual((audit['requested'], audit['recovered'], audit['unresolved']), (2, 2, 0))
        self.assertEqual(audit['anchor_status'], 'matched')
        for link in audit['turns'][0]['sources']:
            self.assertEqual(link['sha256'] if 'sha256' in link else link['source_sha256'],
                hashlib.sha256(Path(link['path']).read_bytes()).hexdigest())
            self.assertEqual(link['task_id'], 'ref-conv<::>1'); self.assertEqual(link['anchor_line'], 3)

    def test_missing_previous_targets_remain_missing(self):
        r, records = fixture(); records[0]['targets'] = []
        result = self.recover(r, records)
        self.assertEqual([p['turn_id'] for p in result['reference_history']], [2])
        self.assertEqual(result['reference_history_recovery']['unresolved'], 1)

    def test_null_previous_targets_remain_missing(self):
        r, records = fixture(); records[0]['targets'] = None
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['unresolved'], 1)

    def test_missing_previous_task_is_not_replaced_by_agent_text_alone(self):
        r, records = fixture(); result = self.recover(r, records[1:])
        self.assertEqual([p['turn_id'] for p in result['reference_history']], [2])

    def test_missing_anchor_does_not_fallback_to_question_text(self):
        r, records = fixture(); records[2]['task_id'] = 'another-conversation<::>3'
        result = self.recover(r, records)
        self.assertNotIn('reference_history', result)
        self.assertEqual(result['reference_history_recovery']['reason'], 'anchor_task_missing')

    def test_duplicate_anchor_is_ambiguous_even_when_text_is_identical(self):
        r, records = fixture(); records.append(copy.deepcopy(records[2]))
        result = self.recover(r, records)
        self.assertNotIn('reference_history', result)
        self.assertEqual(result['reference_history_recovery']['reason'], 'anchor_task_ambiguous')

    def test_duplicate_prior_task_keeps_only_independently_matched_turns(self):
        r, records = fixture(); records.append(copy.deepcopy(records[0]))
        result = self.recover(r, records)
        self.assertEqual([p['turn_id'] for p in result['reference_history']], [2])
        self.assertEqual(result['reference_history_recovery']['turns'][0]['reason'], 'previous_task_ambiguous')

    def test_conversation_id_conflict_is_not_ignored(self):
        r, records = fixture(); records[2]['conversation_id'] = 'other-conversation'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['recovered'], 0)

    def test_saved_current_gold_confirms_reference_version_without_entering_history(self):
        r, records = fixture(); records[2]['targets'][0]['text'] = 'REVISED_CURRENT_REFERENCE'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['reason'], 'source_current_reference_missing_or_mismatch')
        self.assertNotIn('reference_history', result)
        self.assertEqual(result['gold'], r['gold'])

    def test_missing_current_gold_does_not_fabricate_or_replace_it(self):
        r, records = fixture(); r['gold'] = None
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['recovered'], 2)
        self.assertEqual(result['reference_history_recovery']['current_reference_check'], 'not_available')
        self.assertIsNone(result['gold'])

    def test_incorrect_source_turn_alignment_is_unresolved(self):
        r, records = fixture(); records[0]['turn'] = '2'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['turns'][0]['reason'], 'source_identity_or_turn_mismatch')

    def test_saved_dataset_turn_mismatch_prevents_recovery(self):
        r, records = fixture(); r['dataset_turn'] = '4'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['reason'], 'saved_target_identity_or_turn_mismatch')

    def test_question_prefix_checks_all_prior_questions(self):
        r, records = fixture(); records[2]['input'][0]['text'] = 'Wrong first question'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['reason'], 'source_question_prefix_mismatch')

    def test_strip_only_question_normalization_matches_upstream_loader(self):
        r, records = fixture()
        for task in records:
            for message in task['input']:
                if message['speaker'] == 'user': message['text'] = '\n ' + message['text'] + ' \n'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['recovered'], 2)

    def test_internal_whitespace_changes_are_not_fuzzy_matched(self):
        r, records = fixture(); records[2]['input'][0]['text'] = 'Who  led the first event?'
        self.assertEqual(self.recover(r, records)['reference_history_recovery']['recovered'], 0)

    def test_future_or_misaligned_input_messages_in_anchor_are_rejected(self):
        r, records = fixture(); records[2]['input'].append(dict(speaker='agent', text='CURRENT_ANSWER'))
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['reason'], 'source_message_turn_alignment_invalid')

    def test_wrong_domain_and_conflicting_saved_dataset_are_rejected(self):
        r, records = fixture(); records[2]['Collection'] = 'mt-rag-fiqa-other'
        self.assertEqual(self.recover(r, records)['reference_history_recovery']['reason'], 'source_collection_mismatch')
        r['input_metadata']['dataset'] = 'govt'
        self.assertEqual(self.recover(r, fixture()[1])['reference_history_recovery']['reason'],
                         'saved_dataset_identifier_missing_or_conflicting')

    def test_explicit_ibmcloud_collection_alias_matches_cloud(self):
        r, records = fixture(); r['domain'] = r['input_metadata']['dataset'] = 'cloud'
        for task in records: task['Collection'] = 'mt-rag-ibmcloud-elser-512-100-20240502'
        self.assertEqual(self.recover(r, records)['reference_history_recovery']['recovered'], 2)

    def test_different_collection_versions_across_exports_are_unresolved(self):
        r, records = fixture(); second = copy.deepcopy(records)
        for task in second: task['Collection'] = 'mt-rag-clapnq-different-version'
        result = self.recover(r, records, second)
        self.assertEqual(result['reference_history_recovery']['reason'], 'anchor_dataset_versions_disagree')

    def test_disagreeing_reference_exports_are_not_silently_selected(self):
        r, records = fixture(); second = copy.deepcopy(records)
        second[0]['targets'][0]['text'] = second[1]['input'][1]['text'] = second[2]['input'][1]['text'] = 'DIFFERENT_REFERENCE'
        result = self.recover(r, records, second)
        self.assertEqual(result['reference_history_recovery']['turns'][0]['reason'], 'reference_exports_disagree')

    def test_prior_task_targets_must_confirm_anchored_reference_answer(self):
        r, records = fixture(); records[0]['targets'][0]['text'] = 'Different target, same question'
        result = self.recover(r, records)
        self.assertEqual(result['reference_history_recovery']['unresolved'], 1)

    def test_multiple_reference_variants_use_the_anchored_answer(self):
        r, records = fixture(); records[0]['targets'].insert(0, dict(text='ANOTHER_VALID_REFERENCE_VARIANT'))
        result = self.recover(r, records)
        self.assertEqual(result['reference_history'][0]['gold_answer'], 'REFERENCE_PREVIOUS_1')

    def test_current_and_future_answers_never_enter_previous_reference_history(self):
        r, records = fixture(); result = self.recover(r, records)
        prior = json.dumps(result['reference_history'])
        self.assertNotIn('REFERENCE_CURRENT_ONLY', prior); self.assertNotIn('REFERENCE_FUTURE_ONLY', prior)
        self.assertEqual(result['gold'], r['gold'])

    def test_document_fields_are_skipped_without_decoding_or_retaining_them(self):
        r, records = fixture(); original = json.JSONDecoder.raw_decode
        def guard(decoder, text, idx=0):
            if text[idx:].startswith('"HISTORICAL_DOCUMENT_MUST_NOT_DECODE'):
                raise AssertionError('Document text must not be JSON decoded')
            return original(decoder, text, idx)
        with patch.object(json.JSONDecoder, 'raw_decode', guard): result = self.recover(r, records)
        self.assertNotIn('HISTORICAL_DOCUMENT', json.dumps(result))
        projected = project_json(json.dumps(records[0]), ANSWER_FIELDS)
        self.assertNotIn('contexts', projected)

    def test_selective_reader_handles_escaped_and_nested_unselected_documents(self):
        r, records = fixture()
        records[0]['contexts'] = [{'text': 'quote " newline\n and brackets } ] \\', 'nested': [dict(a='secret')]}]
        self.assertEqual(self.recover(r, records)['reference_history_recovery']['recovered'], 2)

    def test_conflicting_explicit_history_is_not_overwritten(self):
        r, records = fixture()
        r['reference_history'] = [dict(turn_id=1, question=r['history'][0]['content'],
            gold_answer='EXPLICIT_CONFLICT', provenance='authorized explicit source')]
        before = copy.deepcopy(r)
        with self.assertRaisesRegex(ValueError, 'conflicts'): self.recover(r, records)
        self.assertEqual(r, before)

    def test_actual_exposed_history_and_unexposed_rag_outputs_are_preserved(self):
        r, records = fixture(); before = build_mtrag_case_input(r)
        after = build_mtrag_case_input(self.recover(r, records)); validate_mtrag_case(after)
        for field in ['conversation_history', 'generation_history', 'history_evidence']:
            self.assertEqual(before[field], after[field])
        self.assertEqual(after['conversation_context']['history_mode']['generation'], 'question_only')
        self.assertNotIn('REFERENCE_PREVIOUS', json.dumps(catalog(after, 'H')))
        self.assertEqual(after['conversation_context']['previous_turns'][0]['rag_answer'], 'RECORDED_RAG_A1')

    def test_all_current_evidence_is_identical_and_original_row_is_not_mutated(self):
        r, records = fixture(); untouched = copy.deepcopy(r)
        before, after = build_mtrag_case_input(r), build_mtrag_case_input(self.recover(r, records))
        for field in ['original_question','original_rag_answer','gold_answer','retrieved_candidates',
                      'generation_context','source_documents','indexed_chunks','trace_status','pipeline_metadata']:
            self.assertEqual(before[field], after[field])
        self.assertEqual(len(after['retrieved_candidates']), 20); self.assertEqual(len(after['generation_context']), 5)
        self.assertEqual(reranking_document_metrics(before), reranking_document_metrics(after))
        self.assertEqual(r, untouched)

    def test_gold_blind_static_and_dynamic_question_inputs_remain_original(self):
        from question_generation.b2_dynamic_method.early_version.dynamic_followup_q import build_prompt
        from question_generation.b1_xie_method.xie_method import DECOMPOSITION_PROMPT
        r, records = fixture(); before = build_mtrag_case_input(r)
        after = build_mtrag_case_input(self.recover(r, records))
        def dynamic(c): return build_prompt(c['conversation_history'], c['original_question'], c['original_rag_answer'], [])
        def static(c): return DECOMPOSITION_PROMPT.replace('$QUESTION', c['original_question'])
        self.assertEqual(dynamic(before), dynamic(after)); self.assertEqual(static(before), static(after))
        self.assertNotIn('REFERENCE_PREVIOUS', dynamic(after)); self.assertNotIn('REFERENCE_PREVIOUS', static(after))

    def test_cli_enrichment_is_offline_and_writes_new_audit(self):
        r, records = fixture(); path = self.source(records)
        dataset = self.root / 'Vector.json'; dataset.write_text(json.dumps([r]))
        output = self.root / 'new-run'
        with contextlib.redirect_stdout(io.StringIO()), patch(
                'error_classification.evidence_staged_method.api.multiturn_runner.MultiturnRunner',
                side_effect=AssertionError('Offline prep must not construct a client')):
            main(['--input', str(dataset), '--output', str(output), '--reference-tasks', str(path)])
        prepared = json.loads((output / 'classifier_inputs.json').read_text())[0]
        self.assertEqual(prepared['reference_history_recovery']['recovered'], 2)
        self.assertTrue((output / 'reference_history_recovery.json').is_file())
        self.assertFalse(json.loads((output / 'manifest.json').read_text())['inference_performed'])

    def test_default_loader_remains_unchanged_without_opt_in(self):
        r, records = fixture(); path = self.root / 'Vector.json'; path.write_text(json.dumps([r]))
        result = load_mtrag_cases(path)[0]
        self.assertEqual(result, build_mtrag_case_input(r))
        self.assertNotIn('reference_history_recovery', result)
        self.assertEqual(result['conversation_context']['reference_history'], [])

    def test_incompatible_reference_context_cannot_reuse_old_checkpoint_inputs(self):
        r, records = fixture(); before = build_mtrag_case_input(r)
        after = build_mtrag_case_input(self.recover(r, records))
        directory = self.root / 'old'; directory.mkdir()
        (directory / 'classifier_inputs.json').write_text(json.dumps([before]))
        with self.assertRaisesRegex(ValueError, 'conversation context'): load_recovery_cache(directory, [after])

    def test_original_references_are_shared_without_interchanging_rag_executions(self):
        r, records = fixture(); second = copy.deepcopy(r)
        second['run'] = 'different-rag-execution'; second['history'][1]['content'] = 'OTHER_RUN_RAG_A1'
        second['generator_history_evidence']['target_fingerprint'] = target_fingerprint(second)
        first, other = self.recover(r, records), self.recover(second, records)
        self.assertEqual(first['reference_history'], other['reference_history'])
        self.assertNotEqual(first['history'], other['history'])


if __name__ == '__main__': unittest.main()
