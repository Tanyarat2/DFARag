"""No reference leakage; distinct stage evidence; independent per-field contracts."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from Question_generation.B2 import evidence_only as engine, evidence_guided as b2
from Question_generation.B2.observed_attribution import (
    ACCESS_POLICY, CODES, RULES, clean_row, field_pack, initial_coverage,
    load_observed_cases, prepare_observed, validate_attribution,
)
from Question_generation.B2.build_viewer import render_report
from .test_b2_stage_evidence import row_with_experiment


def row():
    value = row_with_experiment()
    # Original input has both facts; a later experiment drops the cost evidence.
    for items in (value['retrieval_experiment']['record']['candidates'],
                  value['reranking_experiment']['record']['selected_passages'],
                  value['reranking_experiment']['record']['reranked_candidates']):
        for passage in items:
            if passage['id'] == 'r3':
                passage['text'] = 'Revenue is 10.'
    value['generation_trace'] = {'status': 'exact_match', 'turn': {
        'question': value['question'], 'answer': value['answer'],
        'passages': copy.deepcopy(value['selected_passages']), 'history': []}}
    value['answerability'] = 'SECRET ANSWERABILITY'
    return value


def case():
    return prepare_observed(row(), include_saved_experiment=True)


def response(pack, catalog, result='unknown', *, basis='record_comparison', statuses=None):
    keys = list(catalog)
    statuses = statuses or ['unknown'] * len(RULES[pack['code']])
    return {'code': pack['code'], 'result': result, 'reason': 'A scoped fixture comparison.',
        'basis': basis, 'inspection': 'complete',
        'inspected_ids': [r['chunk_id'] for r in pack['scoped_records']],
        'checks': [{'condition': condition, 'status': status,
                    'reason': 'Compare the actual requested fact and its original source.',
                    'citation_ids': keys if status != 'unknown' else []}
                   for condition, status in zip(RULES[pack['code']], statuses)],
        'evidence_ids': keys, 'probe_ids': [], 'observations': []}


class Runner:
    model_settings = {'question_generation': {'model': 'stub'}, 'probe_answer': {'model': 'stub'},
                      'field_attribution': {'model': 'stub'}}

    def __init__(self, *, wrong_probe=False, fail_field=None, fail_answer=False):
        self.calls = []
        self.wrong_probe, self.fail_field, self.fail_answer = wrong_probe, fail_field, fail_answer

    def call_json(self, role, prompt, payload, validator):
        raw = json.dumps(payload)
        for secret in ('SECRET REFERENCE', 'SECRET GOLD', 'SECRET ANNOTATOR', 'SECRET LABEL',
                       'JUDGE REASON', 'SECRET ANSWERABILITY', 'HIDDEN'):
            assert secret not in raw, (role, secret)
        self.calls.append((role, copy.deepcopy(payload)))
        if role == 'requirement_extraction':
            value = {'turn_intent': {'function': 'information_request', 'response_action': 'Provide the requested revenue and costs.',
                'current_quote': payload['question'], 'history_anchor': None},
                'requirements': [{'id': 'R1', 'information_need': 'Revenue and costs requested by the user.',
                'anchor': {'source': 'question', 'history_index': None, 'quote': payload['question']}}]}
        elif role == 'upstream_coverage':
            value = {'inspections': [{'source': source, 'inspected_ids': ids}
                                    for source, ids in payload['source_groups'].items()],
                'cells': [{'requirement_id': req['id'], 'source': source, 'status': 'unknown',
                'witnesses': [], 'gap': 'Fixture leaves coverage unresolved.'}
                for req in payload['requirements'] for source, ids in payload['source_groups'].items()]}
        elif role == 'question_generation':
            if payload['allow_stop']:
                value = {'stop': True, 'reason': 'All available stage comparisons have been inspected.'}
            else:
                stage = payload['allowed_stages'][0]
                targets = payload['stage_packs'][stage]['probe_targets']
                target = payload['required_probe_target'] or next(iter(targets))
                value = {'stop': False, 'reason': 'Trace the exact requested facts in recorded evidence.',
                    'stage': stage, 'probe_target': target, 'codes': [targets[target]['code']],
                    'requirement_ids': ['R1'], 'question': f'For {stage} {target}, compare revenue and costs in the named records.',
                    'probe_style': 'information_list', 'suggested_search_query': ''}
                if payload.get('upstream_next'):
                    check = payload['upstream_next']
                    value['requirement_ids'] = check['requirement_ids']
                    value['question'] = check['goal'] + ' Inspect ' + ', '.join(check['focus_record_ids']) + '.'
        elif role == 'question_review':
            value = {'accepted': True, 'reason': 'A neutral scoped source comparison.', 'factual_target': 'Revenue and costs.'}
        elif role == 'probe_answer':
            if self.fail_answer:
                raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'bad probe citation'}])
            value = {'answer': 'No cost candidate can be found.' if self.wrong_probe else 'Compare the actual sources for each fact.',
                     'abstained': False, 'evidence_ids': list(payload['citation_catalog'])[:1], 'open_gap': ''}
        elif role == 'hypothesis_review':
            keys = list(payload['citation_catalog'])
            retrieval = payload['stage'] == 'Retrieval'
            value = {'hypotheses': [{'code': code, 'state': 'ruled_out' if code == 'E6' else 'evidence_sufficient',
                'reason': 'Actual sources provide the available scoped comparison.', 'evidence_ids': keys}
                for code in payload['eligible_codes']], 'next_check': None,
                'e6_contrast': {'outcome': 'other_requirement' if retrieval else 'untested',
                    'reason': 'Candidate facts address the requested revenue or costs.' if retrieval else 'Not a Retrieval check.',
                    'evidence_ids': keys if retrieval else [], 'counterprobe_ids': [],
                    'candidate_ids': [r['chunk_id'] for r in payload['scoped_records'] if r['source'] == 'retrieved_candidates'
                                      and not r['chunk_id'].endswith(':__inventory__')][:1] if retrieval else [],
                    'alternatives': [{'kind': kind, 'state': 'supported' if kind == 'other_requirement' else 'unknown',
                        'reason': 'The fixture candidate answers one requested aspect.', 'evidence_ids': keys}
                        for kind in ('other_requirement', 'counterevidence', 'partial_coverage', 'scope_constraint')] if retrieval else []},
                'stop_reason': 'No distinct unresolved comparison remains on these fixture records.'}
        elif role == 'field_attribution':
            code = payload['code']
            if code == self.fail_field:
                raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'bad field citation'}])
            catalog = payload['citation_catalog']
            value = response(payload, catalog)
            if code == 'E7':
                # Ground the finding in the later candidates/selected records,
                # even when an earlier probe mistakenly denied the passage exists.
                texts = [r['text'] for r in payload['scoped_records'] if not r['chunk_id'].endswith(':__inventory__')]
                assert any('costs are 6' in t for t in texts)
                assert 'reranking_trace' in {r['source'] for r in payload['scoped_records']}
                value = response(payload, catalog, 'supported', statuses=['met'] * len(RULES[code]))
            elif code == 'E12':
                assert any('Costs are 6.' in r['text'] for r in payload['scoped_records'] if r['source'] == 'selected_context')
                value = response(payload, catalog, 'supported', statuses=['met'] * len(RULES[code]))
            elif code in {'E15', 'E16'}:
                # The fixture has a number but no temporal assertion.
                value = response(payload, catalog, 'not_applicable' if code == 'E15' else 'unknown',
                    statuses=['not_met', 'unknown'] if code == 'E15' else None)
        else:
            raise AssertionError(role)
        validator(value)
        return value


class EvidenceOnlyTests(unittest.TestCase):
    def test_native_jsonl_turn_links_query_reranking_and_actual_generation_input(self):
        value = row()
        selected = value['selected_passages']
        ranked = [dict(selected[0], rerank_rank=1), {'id': 'dropped', 'text': 'Another fact.', 'rerank_rank': 2}]
        value['original_retrieved_candidates'] = ranked
        value['original_reranking_trace'] = {'documents': ranked, 'selected_passages': selected}
        turn = {'conversation_id': value['id'], 'turn': value['turn'], 'raw_user_query': value['question'],
                'answer': value['answer'], 'retrieval_query': 'Prior topic?', 'answer_history': [],
                'generation_passages': copy.deepcopy(selected)}
        value['generation_trace'] = {'status': 'exact_match', 'turn': turn}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'turns.jsonl'
            path.write_text(json.dumps(dict(value, id='other')) + '\n\n' + json.dumps(value), encoding='utf-8-sig')
            prepared, = load_observed_cases(path, requested_ids=[value['id']])
        self.assertFalse(field_pack(prepared, 'E7')['missing_evidence'])
        records = field_pack(prepared, 'E6')['scoped_records']
        self.assertEqual([r['text'] for r in records if r['source'] == 'retrieval_query'], ['Prior topic?'])
        self.assertNotIn('SECRET', json.dumps(prepared))
        del turn['retrieval_query']
        turn['generation_passages'][0]['text'] = 'Actual prompt excerpt.'
        prepared = prepare_observed(value)
        self.assertEqual(prepared['generation_context'][0]['text'], 'Actual prompt excerpt.')
        self.assertTrue(field_pack(prepared, 'E7')['missing_evidence'])
        turn.update(conversation_id='wrong', retrieval_query='Foreign query')
        prepared = prepare_observed(value)
        self.assertFalse(prepared['evidence_policy']['selected_context_exact_trace_match'])
        self.assertNotIn('Foreign query', json.dumps(prepared))

    def test_gold_and_labels_are_removed_before_any_input_preparation(self):
        original = row()
        changed = copy.deepcopy(original)
        changed.update(gold={'malformed': 'DO NOT READ'}, gold_documents='malformed',
            answerability='UNANSWERABLE', gold_support={'status': 'missing'},
            failure_types=['DIFFERENT'], judge_evaluation={'label': 'DIFFERENT'})
        self.assertEqual(prepare_observed(original, True), prepare_observed(changed, True))
        self.assertNotIn('gold', clean_row(original, True))
        self.assertFalse(any(k.startswith('reference_') for k in case()))

    def test_changing_gold_does_not_change_any_model_request_or_result(self):
        changed = row()
        changed.update(gold='OPPOSITE REFERENCE', gold_documents=[], answerability='UNANSWERABLE',
                       failure_types=['E16'], gold_support={'status': 'unavailable'})
        first, second = Runner(), Runner()
        with tempfile.TemporaryDirectory() as temp:
            a = engine.run_case(case(), first, Path(temp) / 'a', budget=3)
            b = engine.run_case(prepare_observed(changed, True), second, Path(temp) / 'b', budget=3)
        self.assertEqual(first.calls, second.calls)
        self.assertEqual(a['failure_type_coverage'], b['failure_type_coverage'])

    def test_direct_python_callers_cannot_reintroduce_reference_fields(self):
        changed = case()
        changed['reference_answer'] = 'FORBIDDEN'
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, 'forbidden'):
            engine.run_case(changed, Runner(), temp, budget=1)

    def test_every_field_has_an_independent_contract(self):
        ledger = initial_coverage(case())
        self.assertEqual(set(ledger), set(CODES))
        self.assertEqual(ledger['E1']['result'], 'unknown')
        self.assertIn('boundaries', ledger['E1']['reason'])
        self.assertEqual(ledger['E4']['result'], 'unknown')
        self.assertEqual(ledger['E11']['result'], 'unknown')
        self.assertEqual(ledger['E12']['result'], 'pending')
        for code in CODES:
            serialized = json.dumps(field_pack(case(), code))
            self.assertNotIn('reference_answer', serialized)
            self.assertNotIn('reference_documents', serialized)
            self.assertNotIn('reference_answerability', serialized)

    def test_planner_receives_code_definitions_and_grounding_cannot_be_tagged_e9(self):
        packs = engine.stage_packs(case())
        self.assertIn('claim_grounding', packs['Generation']['probe_targets'])
        self.assertEqual(packs['Generation']['probe_targets']['claim_grounding']['code'], 'E10')
        payload = {'allowed_stages': ['Generation'], 'stage_packs': packs, 'allow_stop': False,
                   'required_probe_target': 'claim_grounding', 'requirements': [{'id': 'R1'}], 'previous_questions': []}
        plan = {'stop': False, 'reason': 'Check exact original claims against selected evidence.',
            'stage': 'Generation', 'probe_target': 'claim_grounding', 'codes': ['E10'],
            'requirement_ids': ['R1'], 'question': 'Which selected passage supports this original claim?',
            'probe_style': 'document_attribution', 'suggested_search_query': ''}
        engine.validate_plan(plan, payload)
        with self.assertRaisesRegex(ValueError, 'target and its single mechanism code'):
            engine.validate_plan({**plan, 'codes': ['E9']}, payload)

    def test_current_turn_action_changes_priority_without_changing_topic(self):
        self.assertEqual(engine.generation_target_priority({'function': 'information_request'})[0], 'claim_grounding')
        self.assertEqual(engine.generation_target_priority({'function': 'premise_challenge'})[0], 'turn_alignment')
        self.assertEqual(engine.generation_target_priority({'function': 'correction'})[0], 'turn_alignment')

    def test_grounding_and_alignment_are_both_attempted_before_optional_stopping(self):
        runner = Runner()
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=6)
        generation = [t for t in record['turns'] if t['stage'] == 'Generation']
        self.assertEqual([t['probe_target'] for t in generation], ['claim_grounding', 'turn_alignment'])
        self.assertEqual([t['check_codes'] for t in generation], [['E10'], ['E14']])

    def test_turn_intent_requires_real_current_and_historical_anchors(self):
        payload = {'question': 'But the quote excludes installation.', 'conversation_history': [
            {'role': 'assistant', 'content': 'The quoted price is the total installed cost.'}]}
        value = {'turn_intent': {'function': 'premise_challenge', 'response_action': 'Reassess what the quoted price includes.',
            'current_quote': payload['question'], 'history_anchor': {'history_index': 0, 'quote': 'total installed cost'}},
            'requirements': [{'id': 'R1', 'information_need': 'Clarify whether the earlier total-cost premise holds.',
                'anchor': {'source': 'question', 'history_index': None, 'quote': payload['question']}}]}
        engine.validate_requirements(value, payload)
        value['turn_intent']['history_anchor']['quote'] = 'An invented earlier assertion'
        with self.assertRaisesRegex(ValueError, 'historical statement'):
            engine.validate_requirements(value, payload)

    def test_stages_never_mix_later_candidates_with_original_generation_input(self):
        observed = case()
        retrieval, reranking, generation = [field_pack(observed, c) for c in ('E5', 'E7', 'E12')]
        self.assertEqual(retrieval['execution'], reranking['execution'])
        self.assertNotEqual(reranking['execution'], generation['execution'])
        self.assertEqual(generation['execution'], 'original_saved_records')
        self.assertFalse(any('costs are 6' in r['text'] for r in reranking['scoped_records'] if r['source'] == 'selected_context'))
        self.assertTrue(any('Costs are 6' in r['text'] for r in generation['scoped_records'] if r['source'] == 'selected_context'))

    def test_direct_attribution_can_recover_a_reranking_defect_despite_bad_probe(self):
        runner = Runner(wrong_probe=True)
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=3)
            before = len(runner.calls)
            self.assertEqual(engine.run_case(case(), runner, temp, budget=3), record)
            self.assertEqual(len(runner.calls), before)
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(set(record['failure_type_coverage']), set(CODES))
        self.assertEqual(record['failure_type_coverage']['E7']['result'], 'supported')
        self.assertTrue(record['failure_type_coverage']['E7']['provisional'])
        self.assertEqual(record['failure_type_coverage']['E12']['result'], 'supported')
        self.assertFalse(record['failure_type_coverage']['E12']['provisional'])
        self.assertFalse(record['final_attribution']['reference_access'])
        first_judge = next(i for i, (role, _) in enumerate(runner.calls) if role == 'field_attribution')
        self.assertFalse(any(role in {'question_generation', 'probe_answer'} for role, _ in runner.calls[first_judge:]))

    def test_question_budget_does_not_silently_skip_generation_or_field_checks(self):
        runner = Runner(fail_answer=True)
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=1)
        self.assertEqual(record['turns'][0]['stage'], 'Generation')
        self.assertEqual(len(record['turns']), 1)
        self.assertTrue(record['turns'][0]['rag_trace']['abstained'])
        self.assertTrue(all(v.get('attribution_complete') for v in record['failure_type_coverage'].values()))
        self.assertEqual(record['failure_type_coverage']['E7']['result'], 'supported')

    def test_a_failed_field_does_not_discard_other_generation_findings(self):
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), Runner(fail_field='E10'), temp, budget=1)
            self.assertTrue((Path(temp) / 'E10_attribution_failure.json').is_file())
        self.assertEqual(record['failure_type_coverage']['E10']['result'], 'unknown')
        self.assertEqual(record['failure_type_coverage']['E12']['result'], 'supported')

    def test_static_questions_lock_before_answers_and_have_no_answer_feedback(self):
        runner = Runner()
        with tempfile.TemporaryDirectory() as temp:
            engine.run_case(case(), runner, temp, strategy='static', budget=3)
        roles = [role for role, _ in runner.calls]
        self.assertLess(max(i for i, role in enumerate(roles) if role == 'question_generation'), roles.index('probe_answer'))
        self.assertTrue(all(not p['previous_observations'] for role, p in runner.calls if role == 'question_generation'))

    def test_support_gap_is_not_automatically_fabrication(self):
        pack = field_pack(case(), 'E10')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog, 'supported', statuses=['met', 'unknown', 'met'])
        with self.assertRaisesRegex(ValueError, 'every necessary condition'):
            validate_attribution(value, pack, catalog, set())
        value['result'] = 'unknown'
        value['observations'] = [{'description': 'An original claim has no selected support.',
                                 'relationship': 'not_found', 'citation_ids': list(catalog)[:1]}]
        checked = validate_attribution(value, pack, catalog, set())
        self.assertEqual(checked['observations'][0]['relationship'], 'not_found')

    def test_top_k_absence_cannot_establish_corpus_unanswerability(self):
        pack = field_pack(case(), 'E9')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog, 'supported', basis='exhaustive_corpus_absence', statuses=['met', 'met'])
        with self.assertRaisesRegex(ValueError, 'corpus unanswerability'):
            validate_attribution(value, pack, catalog, set())
        value['basis'] = 'ambiguous_request'
        validate_attribution(value, pack, catalog, set())

    def test_non_applicability_requires_a_complete_answer_inspection(self):
        pack = field_pack(case(), 'E15')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog, 'not_applicable', statuses=['not_met', 'unknown'])
        value['inspection'] = 'partial'
        with self.assertRaises(ValueError):
            validate_attribution(value, pack, catalog, set())
        value['inspection'] = 'complete'
        value['inspected_ids'] = value['inspected_ids'][:1]
        with self.assertRaisesRegex(ValueError, 'every scoped record'):
            validate_attribution(value, pack, catalog, set())

    def test_catalog_cannot_be_used_to_forge_source_quotes_or_probe_ids(self):
        pack = field_pack(case(), 'E13')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog)
        value['evidence_ids'] = ['invented']
        with self.assertRaises(ValueError):
            validate_attribution(value, pack, catalog, set())
        value['evidence_ids'] = list(catalog)
        value['probe_ids'] = ['probe_from_another_execution']
        with self.assertRaises(ValueError):
            validate_attribution(value, pack, catalog, set())

    def test_each_positive_condition_needs_its_own_relevant_source_roles(self):
        pack = field_pack(case(), 'E7')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog, 'supported', statuses=['met'] * len(RULES['E7']))
        # Other conditions and top-level evidence still cite every source; that
        # must not mask a missing candidate witness for essential support.
        value['checks'][0]['citation_ids'] = [next(k for k, v in catalog.items()
                                                 if v['chunk_id'].startswith('original_question:'))]
        with self.assertRaisesRegex(ValueError, 'required source role'):
            validate_attribution(value, pack, catalog, set())

    def test_reranking_cutoff_can_cite_trace_without_repeating_candidate_witness(self):
        pack = field_pack(case(), 'E7')
        catalog = engine.citation_catalog(pack['scoped_records'])
        find = lambda source: next(cid for cid, q in catalog.items() if q['chunk_id'].startswith(source + ':'))
        question, candidate, selected, trace = [find(s) for s in
            ['original_question', 'retrieved_candidates', 'selected_context', 'reranking_trace']]
        value = response(pack, catalog, 'supported', statuses=['met', 'met', 'met'])
        value['evidence_ids'] = [question, candidate, selected, trace]
        value['checks'][0]['citation_ids'] = [candidate]
        value['checks'][1]['citation_ids'] = [trace]
        value['checks'][2]['citation_ids'] = [selected]
        validate_attribution(value, pack, catalog, set())
        value['checks'][1]['citation_ids'] = [selected]
        with self.assertRaisesRegex(ValueError, 'reranking_trace'):
            validate_attribution(value, pack, catalog, set())

    def test_negative_omission_can_use_the_answer_as_its_counterwitness(self):
        original = row()
        original['question'] = 'What is revenue?'
        original['generation_trace']['turn']['question'] = original['question']
        pack = field_pack(prepare_observed(original), 'E12')
        catalog = engine.citation_catalog(pack['scoped_records'])
        find = lambda source: next(cid for cid, q in catalog.items() if q['chunk_id'].startswith(source + ':'))
        question, answer, selected = [find(s) for s in ['original_question', 'original_answer', 'selected_context']]
        value = response(pack, catalog, 'not_supported', statuses=['met', 'met', 'not_met'])
        value['evidence_ids'] = [question, answer, selected]
        value['checks'][0]['citation_ids'] = [question]
        value['checks'][1]['citation_ids'] = [selected]
        value['checks'][2]['citation_ids'] = [answer]
        validate_attribution(value, pack, catalog, set())

    def test_negative_precision_does_not_require_positive_candidate_loss_proof(self):
        pack = field_pack(case(), 'E8')
        catalog = engine.citation_catalog(pack['scoped_records'])
        find = lambda source: next(cid for cid, q in catalog.items() if q['chunk_id'].startswith(source + ':'))
        question, selected, trace = [find(s) for s in ['original_question', 'selected_context', 'reranking_trace']]
        value = response(pack, catalog, 'not_supported', statuses=['not_met', 'met'])
        value['evidence_ids'] = [question, selected, trace]
        value['checks'][0]['citation_ids'] = [selected]
        value['checks'][1]['citation_ids'] = [selected, trace]
        validate_attribution(value, pack, catalog, set())

    def test_static_invalid_plans_are_bounded_and_do_not_block_field_assessment(self):
        class InvalidPlans(Runner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'question_generation':
                    self.calls.append((role, copy.deepcopy(payload)))
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Invalid plan'}])
                return super().call_json(role, prompt, payload, validator)
        runner = InvalidPlans()
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, strategy='static', budget=1)
        self.assertLessEqual(sum(role == 'question_generation' for role, _ in runner.calls), 4)
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['failure_type_coverage']['E7']['result'], 'supported')

    def test_chunks_require_observed_source_boundaries_instead_of_gold(self):
        original = row()
        original['original_source_documents'] = [{'id': 'doc', 'doc_id': 'doc', 'text': 'Revenue is 10. Costs are 6.'}]
        original['original_indexed_chunks'] = [
            {'id': 'a', 'doc_id': 'doc', 'text': 'Revenue is 10.'}, {'id': 'b', 'doc_id': 'doc', 'text': 'Costs are 6.'}]
        prepared = prepare_observed(original, True)
        for code in ('E1', 'E2', 'E3'):
            self.assertFalse(field_pack(prepared, code)['missing_evidence'])
        self.assertEqual(len(prepared['chunk_boundaries']), 2)
        original['original_indexed_chunks'][0]['doc_id'] = 'different'
        original['original_indexed_chunks'][1]['doc_id'] = 'different'
        self.assertTrue(field_pack(prepare_observed(original, True), 'E3')['missing_evidence'])

    def test_original_missed_retrieval_requires_matching_index_and_complete_candidates(self):
        original = row()
        original['original_indexed_chunks'] = [{'id': 'idx', 'text': 'Revenue is 10. Costs are 6.'}]
        original['original_retrieved_candidates'] = [{'id': 'p', 'text': 'Revenue is 10.'}]
        original['trace_status'] = {'retrieved_candidates': 'complete: original top-k pool'}
        prepared = prepare_observed(original)
        self.assertFalse(field_pack(prepared, 'E4')['missing_evidence'])
        original['trace_status'] = {}
        self.assertTrue(field_pack(prepare_observed(original), 'E4')['missing_evidence'])

    def test_viewer_exposes_field_checks_without_gold_or_false_primary_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), Runner(), temp, budget=1)
        html = render_report([{'conversation_id': 'c', 'answer_mode': engine.MODE, 'failed_turns': [record]}],
                             {record['query_id']: {'gold': 'SECRET METADATA GOLD'}}, 'observed.json')
        self.assertIn('Independent E1-E16 field attribution', html)
        self.assertIn('Current turn action and required response', html)
        self.assertIn('Diagnostic target', html)
        self.assertIn('E7 conditions, observations and evidence', html)
        self.assertNotIn('SECRET METADATA GOLD', html)
        self.assertNotIn('class="original-label">Gold answer', html)
        self.assertNotIn('Gold documents', html)
        self.assertNotIn('Primary failure:</b> Unresolved', html)

    def test_cli_preparation_excludes_gold_for_all_roles_and_persisted_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / 'source.json', root / 'runs' / 'no_gold'
            source.write_text(json.dumps([row()]), encoding='utf-8')
            args = SimpleNamespace(input=source, output_dir=output, conversations=1, conversation_id=None,
                include_saved_experiment=True, strategy='dynamic', max_questions=3, model='stub',
                review_model=None, answer_model=None, classifier_model=None, reasoning_effort=None, dry_run=True)
            with patch('builtins.print'):
                engine.main_from_args(args)
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(all(access is False for access in manifest['reference_access'].values()))
            self.assertEqual(manifest['evaluated_codes'], list(CODES))
            text = (output / 'inputs.json').read_text(encoding='utf-8')
            self.assertNotIn('SECRET', text)
            self.assertNotIn('reference_answer', text)
            changed = row()
            changed['gold'] = 'completely different reference'
            source.write_text(json.dumps([changed]), encoding='utf-8')
            with patch('builtins.print'):
                engine.main_from_args(args)  # Excluded data does not change run identity.

    def test_cli_defaults_to_no_gold_and_keeps_requirement_alias(self):
        for flags in ([], ['--coverage', 'requirement-probes']):
            with patch('sys.argv', ['evidence_guided', '--input', 'unused.json', '--output-dir', 'unused', *flags]), \
                    patch.object(engine, 'main_from_args') as dispatch:
                b2.main()
            self.assertEqual(dispatch.call_count, 1)
            args = dispatch.call_args.args[0]
            self.assertEqual(args.coverage, 'requirement-probes' if flags else 'evidence-only')
            self.assertEqual(args.max_questions, 9)
