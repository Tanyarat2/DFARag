"""Full retrospective Q/A, verified exposure and recorded rewrite isolation; offline only."""
import contextlib
import copy
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..api.multiturn_runner import load_recovery_cache
from ..data.models import ConversationTurn
from ..data.multiturn import build_mtrag_case_input, load_mtrag_cases, validate_mtrag_case
from ..evidence.answer_provenance import normalize_answer_sources, generator_passages
from ..evidence.conversation_scope import append_multiturn_context, normalize_resolution, resolve_information_need
from ..evidence.fact_map import catalog
from ..evidence.history_evidence import usable_support, target_fingerprint
from ..evidence.multiturn_prompt import compact_case
from ..evidence.question_hint import question_hint
from ..pipeline.staged import StagedFailureClassifier
from ..run_multiturn import main
from ..validation.validator import reranking_document_metrics, check_citation
from .test_history_evidence import record, facts, trace, FACT, citation
from .test_offline_reliability import Replies
from tests.test_multiturn_classification import row, resolution, OfflineRunner

ROOT = Path(__file__).resolve().parents[3]
VERIFIED = 'recorded-exposure'


def prepared(record=None):
    return build_mtrag_case_input(record if record is not None else row(), history_policy=VERIFIED)


class FullHistoryTests(unittest.TestCase):
    def setUp(self):
        for name, target in (('connect', socket.socket), ('create_connection', socket)):
            block = patch.object(target, name, side_effect=AssertionError('No network in offline regression'))
            block.start(); self.addCleanup(block.stop)

    def test_full_dialogue_is_preserved_without_assuming_exposure(self):
        r = row(); original = copy.deepcopy(r); c = prepared(r)
        self.assertEqual(c['conversation_history'], r['history'])
        self.assertEqual(c['generation_history'], [])
        self.assertEqual(c['history_evidence']['counts'], dict(exposed=0, not_exposed=0, unknown=2))
        self.assertIsNone(c['history_evidence']['proof'])
        self.assertFalse(c['history_evidence']['execution_prompt_verified'])
        self.assertEqual(c['history_evidence']['availability_basis'], 'unknown_original_execution')
        self.assertEqual(r, original)
        validate_mtrag_case(c)

    def test_both_roles_are_exactly_citable_but_not_automatically_true(self):
        c = prepared(record('exposed'))
        refs = catalog(c, 'H')
        self.assertEqual(set(refs), {'H:history_user_0', 'H:history_assistant_1'})
        self.assertIsNone(check_citation(citation(c), c))
        self.assertFalse(usable_support(c, citation(c)))
        self.assertTrue(any(p.get('history_metadata', {}).get('role') == 'assistant'
                            for p in generator_passages(c).values()))

    def test_unverified_supported_and_contradicted_history_keep_grounding_rules(self):
        for grounding, expected in [('unverified', 'unknown'), ('supported', 'present'), ('contradicted', 'unknown')]:
            with self.subTest(grounding=grounding):
                c = prepared(record('exposed', grounding))
                t = trace(c)
                self.assertEqual(t['facts'][0]['generator']['status'], expected)
                self.assertEqual(t['facts'][0]['history_coverage']['history_matches'][0]['exposure'], 'exposed')
                self.assertEqual(t['facts'][0]['retrieval']['status'], 'missing')
                self.assertNotIn('generation_history', {e['source'] for e in t['facts'][0]['retrieval']['evidence']})

    def test_history_origin_is_mapped_without_inventing_current_passage_support(self):
        r = record('exposed'); r['answer'] = FACT
        r['generator_history_evidence']['target_fingerprint'] = target_fingerprint(r)
        c = prepared(r)
        raw = dict(claims=[dict(claim_id='history_fact', claim=FACT, answer_quote=FACT, occurrence=0,
            source_status='matched', source_matches=[dict(ref='H:history_assistant_1', quote=FACT)],
            contradicting_matches=[], inspected_refs=list(catalog(c, 'GH')), reason='Earlier assistant statement origin.')])
        result = normalize_answer_sources(raw, c)
        self.assertFalse(result['validation_errors'])
        self.assertEqual(result['claims'][0]['source_matches'][0]['ref'], 'H:history_assistant_1')
        self.assertFalse(usable_support(c, citation(c)))

    def test_missing_or_partial_history_stays_incomplete(self):
        r = row(); r.pop('history'); r.pop('conversation')
        c = prepared(r); validate_mtrag_case(c)
        self.assertFalse(c['history_evidence']['exposure_complete'])
        r = row(); r['turn'] = 3; r.pop('conversation')
        c = prepared(r); validate_mtrag_case(c)
        self.assertFalse(c['history_evidence']['exposure_complete'])
        self.assertFalse(c['trace_status']['generation_history'].startswith('complete'))

    def test_current_and_future_turns_cannot_enter_full_history(self):
        r = row(); r['history'].append({'role': 'user', 'content': 'CURRENT_OR_FUTURE'})
        with self.assertRaisesRegex(ValueError, 'future'): prepared(r)

    def test_full_history_projection_tampering_is_rejected(self):
        c = prepared(record('exposed')); c['generation_history'].pop()
        with self.assertRaisesRegex(ValueError, 'Only recorded user'): validate_mtrag_case(c)

    def test_full_history_does_not_change_retrieval_membership_or_thresholds(self):
        r = row(); full, legacy = prepared(r), build_mtrag_case_input(r)
        for field in ('original_question', 'original_rag_answer', 'gold_answer', 'retrieved_candidates', 'generation_context'):
            self.assertEqual(full[field], legacy[field])
        self.assertEqual(reranking_document_metrics(full), reranking_document_metrics(legacy))

    def test_legacy_exposure_mode_remains_explicit_and_conservative(self):
        c = build_mtrag_case_input(record('not_exposed'))
        self.assertNotIn('H:history_assistant_1', catalog(c, 'H'))
        validate_mtrag_case(c)

    def test_recorded_rewrite_is_read_with_original_question_unchanged(self):
        r = row(); r['generation_trace'] = {'turn': {'rewritten_query': 'What was Acme cash flow?'}}
        c = prepared(r)
        self.assertEqual(c['original_question'], r['question'])
        self.assertEqual(c['rewritten_question'], 'What was Acme cash flow?')
        self.assertEqual(question_hint(c)['source_field'], 'generation_trace.turn.rewritten_query')
        self.assertEqual(ConversationTurn.from_case_input(c).to_case_input(), c)

    def test_rewrite_fallbacks_and_missing_rewrite_are_optional(self):
        for field in ('rewritten_question', 'rewritten_query'):
            r = row(); r[field] = 'Recorded alternative wording'
            self.assertEqual(prepared(r)['rewritten_question'], r[field])
        self.assertIsNone(question_hint(prepared()))

    def test_generation_trace_rewrite_precedes_unrelated_top_level_hint(self):
        r = row(); r['rewritten_query'] = 'Different hint'
        r['generation_trace'] = {'turn': {'rewritten_query': 'Actual recorded generation rewrite'}}
        self.assertEqual(prepared(r)['rewritten_question'], 'Actual recorded generation rewrite')

    def test_rewrite_is_not_a_factual_catalog_entry(self):
        r = row(); r['rewritten_query'] = 'UNSUPPORTED_ENTITY revenue was 123456789.'
        c = prepared(r)
        self.assertNotIn('UNSUPPORTED_ENTITY', json.dumps(catalog(c, 'SIRGH')))
        self.assertFalse(any('123456789' in p['quote'] for p in generator_passages(c).values()))

    def test_context_prompt_includes_rewrite_but_not_target_answer_or_gold(self):
        r = row(); r['rewritten_query'] = 'What was Acme cash flow?'; c = prepared(r)
        c['original_rag_answer'] = 'SECRET_TARGET_ANSWER'; c['gold_answer'] = 'SECRET_GOLD'
        runner = Replies([resolution(c)])
        resolve_information_need(runner, c, 1)
        prompt = runner.requests[0]['prompt']
        self.assertIn(r['rewritten_query'], prompt)
        self.assertIn('fallible interpretation aid', prompt)
        self.assertNotIn('SECRET', prompt)
        self.assertIn(c['conversation_history'][1]['content'], prompt)

    def test_rewrite_alone_cannot_certify_an_expanded_information_need(self):
        r = row(); r['rewritten_query'] = 'What was Invented Corp cash flow?'; c = prepared(r)
        raw = resolution(c, need=r['rewritten_query']); raw['evidence'] = []
        result = normalize_resolution(raw, c)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any('history evidence' in e for e in result['validation_errors']))

    def test_shared_and_batched_prompts_receive_hint_and_full_history_basis(self):
        r = row(); r['rewritten_query'] = 'What was Acme cash flow?'; c = prepared(r)
        c['_classification_context'] = {'enabled': True, 'resolution': resolution(c)}
        prompt = append_multiturn_context('Stage instruction', c)
        self.assertIn(r['rewritten_query'], prompt)
        self.assertIn('unknown_original_execution', prompt)
        self.assertIn('factual evidence', prompt)
        packet = compact_case(c, facts(), {}, {})
        self.assertEqual(packet['rewritten_question_hint']['text'], r['rewritten_query'])
        self.assertEqual(packet['preceding_dialogue'], r['history'])
        self.assertEqual(packet['history_evidence']['counts']['unknown'], 2)

    def test_inactive_single_turn_prompt_remains_byte_identical(self):
        c = prepared(); c['rewritten_question'] = 'IGNORE THIS EXTRA HINT'
        self.assertEqual(append_multiturn_context('Exact original prompt\n', c), 'Exact original prompt\n')

    def test_cli_defaults_to_verified_exposure_and_makes_no_model_calls(self):
        r = row(); r['rewritten_query'] = 'What was Acme cash flow?'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); (path / 'input.json').write_text(json.dumps([r]))
            with contextlib.redirect_stdout(io.StringIO()), patch(
                    'error_classification.evidence_staged_method.api.multiturn_runner.MultiturnRunner',
                    side_effect=AssertionError('Offline preparation must not construct a client')):
                main(['--input', str(path / 'input.json'), '--output', str(path / 'out')])
            c = json.loads((path / 'out/classifier_inputs.json').read_text())[0]
            manifest = json.loads((path / 'out/manifest.json').read_text())
            self.assertEqual(c['conversation_history'], r['history'])
            self.assertEqual(c['generation_history'], [])
            self.assertEqual(c['rewritten_question'], r['rewritten_query'])
            self.assertEqual(manifest['history_input_policy'], VERIFIED)
            self.assertFalse(manifest['inference_performed'])

    def test_cli_rejects_unverified_exposure_mode_before_output_or_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'out'
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['--output', str(output), '--history-policy', 'dataset-full-conversation'])
            self.assertFalse(output.exists())

    def test_explicit_legacy_cli_still_accepts_its_exposure_sidecar(self):
        r = record('not_exposed')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'input.json').write_text(json.dumps([r]))
            (path / 'sidecar.json').write_text(json.dumps({'cases': {r['case_id']: {
                'generator_history_evidence': r['generator_history_evidence']}}}))
            with contextlib.redirect_stdout(io.StringIO()):
                main(['--input', str(path / 'input.json'), '--output', str(path / 'out'),
                      '--history-policy', 'recorded-exposure', '--history-evidence', str(path / 'sidecar.json')])
            c = json.loads((path / 'out/classifier_inputs.json').read_text())[0]
            self.assertNotIn('H:history_assistant_1', catalog(c, 'H'))
            self.assertEqual(c['history_evidence']['messages'][1]['exposure'], 'not_exposed')

    def test_dataset_full_mode_does_not_merge_a_conflicting_sidecar(self):
        with self.assertRaisesRegex(ValueError, 'Unknown MTRAG history policy'):
            load_mtrag_cases('unused.json', history_policy='dataset-full-conversation', history_evidence={'cases': {}})

    def test_recovery_rejects_changed_history_policy_or_rewrite(self):
        for change in ('policy', 'rewrite'):
            old = prepared(record('exposed')); old['rewritten_question'] = 'Old recorded hint'
            new = copy.deepcopy(old)
            if change == 'rewrite': new['rewritten_question'] = 'Changed recorded hint'
            else: new = build_mtrag_case_input(row())
            with tempfile.TemporaryDirectory() as directory:
                p = Path(directory); (p / 'classifier_inputs.json').write_text(json.dumps([old]))
                with self.assertRaisesRegex(ValueError, 'unchanged target/execution'):
                    load_recovery_cache(p, [new])

    def test_end_to_end_full_history_and_rewrite_keep_target_and_no_primary(self):
        r = row(); r['rewritten_query'] = 'What was Acme cash flow?'; c = prepared(r)
        runner = OfflineRunner(c)
        result, _ = StagedFailureClassifier(runner, max_passes=1, multiturn=True,
            multiturn_claim_batch_size=0).classify(c)
        self.assertEqual(result['history_input_policy'], VERIFIED)
        self.assertEqual(result['rewritten_question'], r['rewritten_query'])
        self.assertEqual(result['supported_failures'], ['E13'])
        self.assertIsNone(result['primary_failure'])
        self.assertEqual(result['history_evidence']['counts']['unknown'], 2)
        for request in runner.requests:
            if request['stage'].startswith(('staged_', 'multiturn_information_need')):
                self.assertIn(r['rewritten_query'], request['prompt'])

    def test_ten_vector_targets_keep_all_prior_roles_rewrites_and_execution_inputs(self):
        ids = json.loads((ROOT / 'error_classification/evidence_staged_method/pilots/history_vector10_20261124/selected_case_ids.json').read_text())
        rows = {r['case_id']: r for r in json.loads((ROOT / 'dataset/Failure_data/Vector.json').read_text())}
        sidecar = json.loads((ROOT / 'error_classification/evidence_staged_method/pilots/history_vector10_20261124/history_evidence.json').read_text())
        cases = load_mtrag_cases(ROOT / 'dataset/Failure_data/Vector.json', case_ids=ids, history_evidence=sidecar)
        self.assertEqual(len(cases), 10)
        for c in cases:
            r = rows[c['case_id']]
            with self.subTest(case_id=c['case_id']):
                validate_mtrag_case(c)
                self.assertEqual(c['conversation_history'], r['history'])
                self.assertEqual([m['text'] for m in c['generation_history']], [m['content'] for m in r['history'] if m['role'] == 'user'])
                self.assertTrue(all(m['exposure'] == 'exposed' for m in c['generation_history']))
                self.assertTrue(all(m['exposure'] == 'not_exposed' for m in c['history_evidence']['messages'] if m['role'] == 'assistant'))
                self.assertEqual(c['rewritten_question'], r['generation_trace']['turn']['rewritten_query'])
                self.assertEqual(c['original_question'], r['question'])
                self.assertEqual(c['original_rag_answer'], r['answer'])
                self.assertEqual(len(c['retrieved_candidates']), 20)
                self.assertEqual(len(c['generation_context']), 5)
                self.assertEqual([p['text'] for p in c['generation_context']], r['contexts'])


if __name__ == '__main__':
    unittest.main()
