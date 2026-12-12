"""Upstream reviews must not replace the historical evidence of the original answer."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import evidence_guided as b2, evidence_prompts as prompts
from Question_generation.B2.evidence_inputs import prepare_case, evidence_scopes, classifier_input
from Question_generation.B2.inputs import load_cases
from Question_generation.B2.stage_evidence import saved_experiment, experiment_findings, membership_metrics
from Question_generation.B2.stage_viewer import render_stages
from .test_b2_evidence_guided import source_row, assessment, plan, FakeRunner, fake_classifier


def row_with_experiment():
    row = source_row()
    row['gold_documents'] = [{'id': f'r{i}', 'text': f'Reference {i}: costs are 6.'} for i in range(1, 4)]
    ids = ['r1', 'r2', 'r3', 'p1', 'p2', 'p3', 'p4']
    candidates = [{'id': cid, 'text': f'{cid}: costs are 6.' if cid.startswith('r') else f'{cid}: revenue is 10.',
                   'retrieval_rank': i, 'annotator': 'HIDDEN'} for i, cid in enumerate(ids, 1)]
    shared = {'task_id': 'c_1', 'conversation_id': 'c', 'turn': 1, 'question': row['question'],
              'method': 'Raptor', 'rewritten_query': row['question'], 'source_sha256': 'generation-source'}
    row['retrieval_experiment'] = {'source': {'file': 'candidates.jsonl', 'sha256': 'file-a'},
                                 'record': {**shared, 'candidate_k': 7, 'candidates': candidates}}
    ordered = [candidates[2], *candidates[3:], *candidates[:2]]
    row['reranking_experiment'] = {'source': {'file': 'reranked.jsonl', 'sha256': 'file-b'}, 'record': {
        **shared, 'top_k': 5, 'candidate_file_sha256': 'file-a', 'inference_stage': 'new_retrieval_experiment',
        'answer_generation_performed': False,
        'reranked_candidates': [dict(p, rerank_rank=i) for i, p in enumerate(ordered, 1)],
        'selected_passages': ordered[:5]}}
    return row


def prepared_stage(row=None):
    row = row or row_with_experiment()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'data.json'
        path.write_text(json.dumps([row]), encoding='utf-8')
        return prepare_case(row, load_cases(path)[0], include_saved_experiment=True)


def stage_plan(scope):
    return dict(plan(), scope=scope,
                check_type='retrieval_coverage' if scope == 'experiment_retrieval' else 'selection_retention',
                question=('In the later saved experiment, was evidence for costs retrieved?' if scope == 'experiment_retrieval'
                          else 'In the later saved experiment, was useful cost evidence dropped during selection?'))


class StageRunner(FakeRunner):
    def call_json(self, role, prompt, payload, validator):
        if role == 'question_review' and not payload['candidate'].get('stop'):
            contract = payload['candidate_scope_contract']
            is_selection = payload['candidate']['scope'] == 'experiment_selection'
            assert contract['before_after_comparison_required'] is is_selection
            assert contract['selected_evidence_required'] is is_selection
            assert ('experiment_selected' in contract['available_sources']) is is_selection
            assert contract['causation_required_for_question_acceptance'] is False
        if role not in {'question_generation', 'record_answer', 'record_verification'}:
            return super().call_json(role, prompt, payload, validator)
        self.calls.append((role, copy.deepcopy(payload)))
        if role == 'question_generation':
            if prompt == prompts.STATIC_PROMPT:
                assert payload['previous_diagnostic_turns'] == []
                value = {'questions': [stage_plan('experiment_retrieval'), stage_plan('experiment_selection')],
                         'reason': 'Inspect retrieval coverage and selection loss in the saved experiment.'}
            else:
                prior = payload['previous_diagnostic_turns']
                if prior:
                    assert prior[0]['response'] == 'The later experiment retrieved cost evidence.'
                    assert prior[0]['evidence_verification']['status'] == 'supported'
                value = (stage_plan('experiment_retrieval') if not prior else stage_plan('experiment_selection')
                         if len(prior) == 1 else {'stop': True, 'reason': 'Both upstream comparisons inspected; original trace missing.'})
        elif role == 'record_answer':
            self_assert = {p['source'] for p in payload['scoped_records']}
            assert 'selected_context' not in self_assert and 'original_answer' not in self_assert
            quotes = [{'chunk_id': 'original_question:current_question', 'quote': 'costs'},
                      {'chunk_id': 'experiment_retrieved:r1', 'quote': 'costs are 6.'}]
            if payload['scope'] == 'experiment_retrieval':
                answer = 'The later experiment retrieved cost evidence.'
            else:
                quotes.append({'chunk_id': 'experiment_selected:r3', 'quote': 'costs are 6.'})
                answer = 'The later experiment dropped r1 and r2, while retaining r3 with equivalent cost evidence.'
            value = {'answer': answer, 'abstained': False, 'evidence': quotes}
        else:
            value = {'status': 'supported', 'reason': 'This observation describes only the supplied later experiment.',
                     'evidence': payload['proposed_answer']['evidence'],
                     'finding': {'kind': 'retrieval' if payload['scope'] == 'experiment_retrieval' else 'selection',
                                 'coverage': 'sufficient', 'missing_information': '',
                                 'useful_passage_ids': ['experiment_retrieved:r1'] if payload['scope'] == 'experiment_retrieval'
                                 else ['experiment_selected:r3'], 'reason': 'The passage directly reports requested costs.'}}
        validator(value)
        return value


class StageEvidenceTests(unittest.TestCase):
    def test_pair_projection_preserves_provenance_and_excludes_annotation(self):
        case = prepared_stage()
        self.assertTrue(case['saved_experiment']['lineage_verified'])
        self.assertTrue(case['saved_experiment']['retrieval_complete'])
        self.assertIsNone(case['original_retrieved_candidates'])
        for secret in ('SECRET ANNOTATOR', 'SECRET LABEL', 'HIDDEN', 'JUDGE REASON'):
            self.assertNotIn(secret, json.dumps(case))
        scopes = evidence_scopes(case)
        self.assertIsNone(scopes['retrieval_review'])
        self.assertIsNone(scopes['selection_review'])
        self.assertNotIn('experiment_retrieved', json.dumps(scopes['answer_support']))
        self.assertNotIn('original_answer', json.dumps(scopes['experiment_selection']))

    def test_mixed_or_incomplete_pairs_are_rejected(self):
        changes = [lambda r: r['reranking_experiment']['record'].update(question='Other turn'),
                   lambda r: r['reranking_experiment']['record']['selected_passages'][0].update(text='Changed text'),
                   lambda r: r['reranking_experiment']['record']['reranked_candidates'][0].update(retrieval_rank=99),
                   lambda r: r['reranking_experiment']['record']['reranked_candidates'].pop(),
                   lambda r: r['reranking_experiment']['record']['selected_passages'].reverse()]
        for change in changes:
            row = copy.deepcopy(row_with_experiment())
            # Break shared object references in synthetic fixture before mutating one side.
            row = json.loads(json.dumps(row))
            change(row)
            with self.subTest(change=change):
                result = saved_experiment(row)
                self.assertFalse(result['available'])
                self.assertEqual(result['status'], 'invalid_pair')

    def test_hash_mismatch_is_provisional_and_does_not_restore_original_logs(self):
        row = row_with_experiment()
        row['reranking_experiment']['record']['candidate_file_sha256'] = 'different'
        case = prepared_stage(row)
        findings = experiment_findings(case, [])
        self.assertFalse(case['saved_experiment']['lineage_verified'])
        self.assertEqual(findings['threshold_indications'], ['E7', 'E8'])
        self.assertEqual(findings['original_answer_causation'], 'not established')
        self.assertFalse(findings['metrics']['document_mapping_verified'])
        self.assertAlmostEqual(findings['metrics']['lost_fraction'], 2/3)
        self.assertIn('lineage', ' '.join(findings['limitations']))

    def test_missing_pool_is_unknown_and_empty_reference_has_no_threshold(self):
        reference = [{'chunk_id': 'r', 'text': 'x'}]
        metrics = membership_metrics(reference, None, reference)
        self.assertIsNone(metrics['missing_reference_ids'])
        self.assertIsNone(metrics['dropped_reference_ids'])
        self.assertEqual(metrics['selected_reference_ids'], ['r'])
        case = prepared_stage()
        case['stage_audit']['saved_experiment']['metrics'] = membership_metrics([], [], [])
        self.assertEqual(experiment_findings(case, [])['threshold_indications'], [])

    def test_blind_source_guards_require_current_question_and_matching_before_after(self):
        case = prepared_stage()
        for scope in ('experiment_retrieval', 'experiment_selection'):
            payload = b2.answer_payload(case, stage_plan(scope))
            sources = ['original_question', 'experiment_retrieved']
            if scope == 'experiment_selection':
                sources.append('experiment_selected')
            self.assertNotIn('reference_documents', {p['source'] for p in payload['scoped_records']})
            evidence = []
            for source in sources:
                record = next(p for p in payload['scoped_records'] if p['source'] == source)
                evidence.append({'chunk_id': record['chunk_id'], 'quote': record['text']})
            answer = {'answer': 'Scoped observation.', 'abstained': False, 'evidence': evidence}
            b2.validate_scoped_answer(answer, payload)
            for i in range(len(evidence)):
                with self.subTest(scope=scope, missing=sources[i]), self.assertRaises(ValueError):
                    b2.validate_scoped_answer(dict(answer, evidence=evidence[:i]+evidence[i+1:]), payload)
            with self.assertRaises(ValueError):
                b2.validate_plan(dict(stage_plan(scope), scope='answer_support'), case, assessment(), [])

    def test_dynamic_observations_adapt_and_static_is_locked_before_answers(self):
        for strategy in ('dynamic', 'static'):
            runner = StageRunner()
            with tempfile.TemporaryDirectory() as directory:
                result = b2.run_case(prepared_stage(), runner, directory, strategy=strategy,
                                     budget=6, classifier=fake_classifier)
            self.assertEqual(len(result['turns']), 2)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(len(result['saved_experiment_findings']['semantic_probe_observations']), 2)
            prepared = classifier_input(prepared_stage(), result['turns'])
            self.assertEqual(prepared['probe_observations'], [])
            self.assertEqual(prepared['subquestions'], [])
            self.assertIsNone(prepared['retrieved_candidates'])
            self.assertEqual(prepared['generation_context'][0]['chunk_id'], 'p')
            if strategy == 'static':
                roles = [r for r, _ in runner.calls]
                self.assertEqual(roles.count('question_generation'), 1)
                self.assertLess(max(i for i, r in enumerate(roles) if r == 'question_review'), roles.index('record_answer'))

    def test_viewer_keeps_counts_and_original_attribution_distinct(self):
        result = render_stages({'evidence_case': prepared_stage(), 'turns': []})
        self.assertIn('3/3 retrieved; 1 retained', result)
        self.assertIn('2 retrieved references dropped', result)
        self.assertIn('Original-answer cause is not established', result)
        self.assertIn('passage-based indications only', result)
        self.assertIn('not from generated Q&amp;A', result)


if __name__ == '__main__':
    unittest.main()
