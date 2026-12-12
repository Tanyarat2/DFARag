"""Coverage witnesses, equivalent support, stage provenance and blind pair checks."""
import copy
import json
import tempfile
import unittest

from Question_generation.B2 import upstream_evidence as upstream, evidence_only as engine
from Question_generation.B2 import evidence_guided as b2
from Question_generation.B2.observed_attribution import PROBE_TARGETS
from Question_generation.B2.build_viewer import render_upstream_coverage
from .test_b2_evidence_only import Runner, case


def pack(*, stage='Retrieval', execution='original_saved_records', equivalent=False):
    records = [
        {'chunk_id': 'original_question:q', 'source': 'original_question',
         'text': 'List revenue and costs. Do not assume costs increased.'},
        {'chunk_id': 'indexed_chunks:cost', 'source': 'indexed_chunks', 'text': 'Costs are 6.'},
        {'chunk_id': 'retrieved_candidates:cost', 'source': 'retrieved_candidates', 'text': 'Costs are 6.'},
        {'chunk_id': 'retrieved_candidates:revenue', 'source': 'retrieved_candidates', 'text': 'Revenue is 10.'},
        {'chunk_id': 'retrieved_candidates:__inventory__', 'source': 'retrieved_candidates', 'text': 'Two recorded candidates.'},
    ]
    if stage == 'Reranking':
        records = [r for r in records if r['source'] != 'indexed_chunks'] + [
            {'chunk_id': 'selected_context:revenue', 'source': 'selected_context', 'text': 'Revenue is 10.'},
            {'chunk_id': 'reranking_trace:order', 'source': 'reranking_trace', 'text': 'Revenue passed cutoff; cost dropped.'}]
        if equivalent:
            records.append({'chunk_id': 'selected_context:duplicate', 'source': 'selected_context', 'text': 'Costs are 6.'})
    codes = ['E4', 'E5', 'E6'] if stage == 'Retrieval' else ['E7', 'E8']
    return {'stage': stage, 'execution': execution, 'scoped_records': records,
            'eligible_codes': codes, 'probe_targets': {k: {'code': code} for k, (code, _) in PROBE_TARGETS.items() if code in codes}}


REQUIREMENTS = [{'id': 'R1', 'information_need': 'Revenue'}, {'id': 'R2', 'information_need': 'Costs'}]


def payload_for(p):
    return {**p, 'requirements': copy.deepcopy(REQUIREMENTS), 'source_groups': upstream.groups(p),
            'citation_catalog': engine.citation_catalog(p['scoped_records'])}


def matrix_reply(payload, *, mismatch=False):
    """Explicit fixture facts; this stub is not an entailment accuracy test."""
    cells = []
    records = {r['chunk_id']: r for r in payload['scoped_records']}
    for req in payload['requirements']:
        words = ['revenue', 'costs'] if len(payload['requirements']) == 1 else [
            'revenue' if req['id'] == 'R1' else 'costs']
        for source, ids in payload['source_groups'].items():
            useful = [rid for rid in ids if any(word in records[rid]['text'].lower() for word in words)]
            found = {word for word in words if any(word in records[rid]['text'].lower() for rid in useful)}
            status = 'sufficient' if len(found) == len(words) else 'partial' if found else 'insufficient'
            witnesses = []
            for rid in useful:
                witnesses.append({'record_id': rid, 'relationship': 'direct_support',
                    'citation_ids': [cid for cid, q in payload['citation_catalog'].items() if q['chunk_id'] == rid],
                    'reason': 'The fixture explicitly states the requested value.'})
            if not useful and ids:
                rid = ids[0]
                witnesses.append({'record_id': rid, 'relationship': 'intent_mismatch' if mismatch else 'topic_only',
                    'citation_ids': [cid for cid, q in payload['citation_catalog'].items() if q['chunk_id'] == rid],
                    'reason': 'This fixture text states a different requested relation.'})
            cells.append({'requirement_id': req['id'], 'source': source, 'status': status,
                          'witnesses': witnesses, 'gap': '' if status == 'sufficient' else 'The requested value is not established.'})
    return {'inspections': [{'source': source, 'inspected_ids': ids} for source, ids in payload['source_groups'].items()],
            'cells': cells}


def saved_record(p, *, mismatch=False):
    payload = payload_for(p)
    raw = matrix_reply(payload, mismatch=mismatch)
    upstream.validate_matrix(raw, payload)
    return {'requirements': copy.deepcopy(REQUIREMENTS), 'locked_plans': [],
            'upstream_matrices': {p['execution']: {**raw, 'execution': p['execution'], 'status': 'observed'}}}


class PairRunner:
    def __init__(self, order_sensitive=False):
        self.calls = []
        self.order_sensitive = order_sensitive

    def call_json(self, role, prompt, payload, validator):
        self.calls.append(copy.deepcopy(payload))
        result = {'assessments': [], 'combined_observation': 'These passages can contribute complementary facts.'}
        for req in payload['requirements']:
            for i, p in enumerate(payload['passages']):
                relationship = ('direct_support' if i == 0 else 'unrelated') if self.order_sensitive else 'partial_support'
                result['assessments'].append({'record_id': p['chunk_id'], 'requirement_id': req['id'],
                    'relationship': relationship, 'reason': 'A passage-local source comparison.',
                    'citation_ids': [cid for cid, q in payload['citation_catalog'].items() if q['chunk_id'] == p['chunk_id']]})
        validator(result)
        return result


class CoverageRunner(Runner):
    def call_json(self, role, prompt, payload, validator):
        if role == 'upstream_coverage':
            self.calls.append((role, copy.deepcopy(payload)))
            value = matrix_reply(payload)
            validator(value)
            return value
        if role == 'upstream_pair_check':
            self.calls.append((role, copy.deepcopy(payload)))
            return PairRunner().call_json(role, prompt, payload, validator)
        return super().call_json(role, prompt, payload, validator)


class UpstreamEvidenceTests(unittest.TestCase):
    def test_complete_group_inspection_cannot_skip_an_inconvenient_candidate(self):
        payload = payload_for(pack())
        raw = matrix_reply(payload)
        next(i for i in raw['inspections'] if i['source'] == 'retrieved_candidates')['inspected_ids'] = ['retrieved_candidates:revenue']
        with self.assertRaisesRegex(ValueError, 'entire recorded source'):
            upstream.validate_matrix(raw, payload)

    def test_witness_cannot_borrow_a_quote_from_another_passage_or_inventory(self):
        payload = payload_for(pack())
        raw = matrix_reply(payload)
        witness = raw['cells'][0]['witnesses'][0]
        witness['citation_ids'] = [cid for cid, q in payload['citation_catalog'].items() if q['chunk_id'].endswith(':__inventory__')]
        with self.assertRaisesRegex(ValueError, 'exact passage'):
            upstream.validate_matrix(raw, payload)
        raw = matrix_reply(payload)
        raw['cells'][0]['witnesses'][0]['record_id'] = 'retrieved_candidates:__inventory__'
        with self.assertRaisesRegex(ValueError, 'actual passage'):
            upstream.validate_matrix(raw, payload)

    def test_sufficient_requires_useful_witnesses_and_no_remaining_gap(self):
        payload = payload_for(pack())
        raw = matrix_reply(payload)
        cell = next(c for c in raw['cells'] if c['status'] == 'sufficient')
        cell['gap'] = 'A necessary relation is missing.'
        with self.assertRaisesRegex(ValueError, 'Unresolved gaps'):
            upstream.validate_matrix(raw, payload)
        cell['gap'], cell['witnesses'] = '', []
        with self.assertRaisesRegex(ValueError, 'Useful coverage'):
            upstream.validate_matrix(raw, payload)

    def test_empty_recorded_pool_is_insufficient_but_missing_index_is_not_absence(self):
        p = pack()
        p['scoped_records'] = [r for r in p['scoped_records'] if r['source'] != 'indexed_chunks'
                               and (r['source'] != 'retrieved_candidates' or r['chunk_id'].endswith(':__inventory__'))]
        payload = payload_for(p)
        raw = matrix_reply(payload)
        upstream.validate_matrix(raw, payload)
        self.assertEqual(payload['source_groups'], {'retrieved_candidates': []})
        self.assertTrue(all(c['status'] == 'insufficient' for c in raw['cells']))
        record = saved_record(p)
        self.assertFalse(any(t['check']['target'] == 'indexed_coverage' for t in upstream.tasks(record, {'Retrieval': p})))

    def test_coverage_preserves_complementary_requirements_without_inventing_e6(self):
        p = pack()
        record = saved_record(p)
        self.assertEqual(upstream.tasks(record, {'Retrieval': p}), [])
        self.assertEqual({c['status'] for c in record['upstream_matrices'][p['execution']]['cells']
                          if c['source'] == 'retrieved_candidates'}, {'sufficient'})

    def test_index_witness_missing_from_candidates_routes_to_e4_not_automatically_a_label(self):
        p = pack()
        p['scoped_records'] = [r for r in p['scoped_records'] if r['chunk_id'] != 'retrieved_candidates:cost']
        record = saved_record(p)
        tasks = upstream.tasks(record, {'Retrieval': p})
        target = next(t for t in tasks if t['check']['target'] == 'indexed_coverage')
        self.assertEqual(target['check']['requirement_ids'], ['R2'])
        self.assertIn('indexed_chunks:cost', target['check']['focus_record_ids'])
        self.assertNotIn('result', target)
        record['locked_plans'] = [{'upstream_key': target['key']}]
        self.assertFalse(any(t['key'] == target['key'] for t in upstream.tasks(record, {'Retrieval': p})))

    def test_intent_mismatch_check_must_consider_other_requirements_and_counterevidence(self):
        p = pack()
        p['scoped_records'] = [r for r in p['scoped_records'] if r['chunk_id'] != 'retrieved_candidates:cost']
        p['scoped_records'].append({'chunk_id': 'retrieved_candidates:noise', 'source': 'retrieved_candidates',
                                    'text': 'The river bank eroded in a flood.'})
        record = saved_record(p)
        cell = next(c for c in record['upstream_matrices'][p['execution']]['cells']
                    if c['requirement_id'] == 'R2' and c['source'] == 'retrieved_candidates')
        cell['witnesses'].append({'record_id': 'retrieved_candidates:noise', 'relationship': 'intent_mismatch'})
        check = next(t['check'] for t in upstream.tasks(record, {'Retrieval': p}) if t['check']['target'] == 'meaning_countercheck')
        self.assertEqual(check['requirement_ids'], ['R1', 'R2'])
        self.assertIn('counterevidence', check['goal'])

    def test_equivalent_selected_support_prevents_a_dropped_id_from_routing_as_e7(self):
        p = pack(stage='Reranking', equivalent=True)
        self.assertFalse(any(t['check']['target'] == 'selection_retention'
                             for t in upstream.tasks(saved_record(p), {'Reranking': p})))

    def test_e7_checks_necessity_and_all_selected_substitutes(self):
        p = pack(stage='Reranking')
        target = next(t for t in upstream.tasks(saved_record(p), {'Reranking': p}) if t['check']['target'] == 'selection_retention')
        self.assertEqual(target['check']['requirement_ids'], ['R2'])
        self.assertEqual(target['check']['pair_record_ids'], ['retrieved_candidates:cost', 'selected_context:revenue'])
        self.assertIn('reranking_trace:order', target['check']['record_ids'])
        self.assertIn('equivalent support', target['check']['goal'])

    def test_e8_comparison_is_against_all_requirements_even_if_one_aspect_is_missing(self):
        p = pack(stage='Reranking')
        record = saved_record(p)
        # Revenue supports R1; it must not become a suspicious E8 passage simply
        # because it does not establish costs for R2.
        self.assertFalse(any(t['check']['target'] == 'selection_relevance'
                             for t in upstream.tasks(record, {'Reranking': p})))
        p['scoped_records'].append({'chunk_id': 'selected_context:noise', 'source': 'selected_context',
                                   'text': 'The river bank eroded.'})
        record = saved_record(p)
        for c in record['upstream_matrices'][p['execution']]['cells']:
            if c['source'] == 'selected_context':
                c['witnesses'].append({'record_id': 'selected_context:noise', 'relationship': 'unrelated'})
        check = next(t['check'] for t in upstream.tasks(record, {'Reranking': p}) if t['check']['target'] == 'selection_relevance')
        self.assertEqual(check['requirement_ids'], ['R1', 'R2'])
        self.assertIn('EVERY requirement', check['goal'])

    def test_pair_checker_is_blind_to_stage_membership_and_checks_both_orders(self):
        p = pack(stage='Reranking')
        runner = PairRunner()
        check = {'requirement_ids': ['R2'], 'pair_record_ids': ['retrieved_candidates:cost', 'selected_context:revenue']}
        value = upstream.compare_pair(check, p, REQUIREMENTS, runner, engine.citation_catalog)
        self.assertEqual(value['status'], 'consistent')
        self.assertEqual([x['chunk_id'] for x in runner.calls[1]['passages']], ['passage_2', 'passage_1'])
        for call in runner.calls:
            raw = json.dumps(call)
            for hidden in ('selected_context', 'retrieved_candidates', 'reranking_trace', 'rank', 'E7', 'gold', 'status'):
                self.assertNotIn(hidden, raw)
        self.assertEqual(value['orders'][0]['assessments'][0]['record_id'], 'retrieved_candidates:cost')
        self.assertEqual(value['orders'][0]['assessments'][0]['evidence'][0]['quote'], 'Costs are 6.')

    def test_order_bias_remains_explicitly_unresolved(self):
        p = pack(stage='Reranking')
        value = upstream.compare_pair({'requirement_ids': ['R2'],
            'pair_record_ids': ['retrieved_candidates:cost', 'selected_context:revenue']},
            p, REQUIREMENTS, PairRunner(order_sensitive=True), engine.citation_catalog)
        self.assertEqual(value['status'], 'order_sensitive')

    def test_relevant_counterevidence_is_not_a_drift_or_irrelevance_trigger(self):
        p = pack(stage='Reranking')
        p['scoped_records'] = [r for r in p['scoped_records'] if r['source'] != 'selected_context'] + [
            {'chunk_id': 'selected_context:cost', 'source': 'selected_context',
             'text': 'Costs fell from 8 to 6.'},
            {'chunk_id': 'selected_context:revenue', 'source': 'selected_context', 'text': 'Revenue is 10.'}]
        record = saved_record(p)
        cost_cell = next(c for c in record['upstream_matrices'][p['execution']]['cells']
                         if c['source'] == 'selected_context' and c['requirement_id'] == 'R2')
        for w in cost_cell['witnesses']:
            w['relationship'] = 'counterevidence'
        self.assertEqual(upstream.tasks(record, {'Reranking': p}), [])

    def test_another_execution_or_field_cannot_borrow_coverage(self):
        p = pack()
        record = saved_record(p)
        other = pack(execution='saved-experiment:other')
        self.assertIsNone(upstream.scoped_matrix(record, other))
        reranking = pack(stage='Reranking')
        self.assertFalse(any(c['source'] == 'indexed_chunks' for c in upstream.scoped_matrix(record, reranking)['cells']))

    def test_end_to_end_lost_support_routes_a_scoped_pair_and_independent_judge(self):
        runner = CoverageRunner()
        with tempfile.TemporaryDirectory() as temp:
            result = engine.run_case(case(), runner, temp, budget=3)
            before = len(runner.calls)
            self.assertEqual(engine.run_case(case(), runner, temp, budget=3), result)
            self.assertEqual(before, len(runner.calls))
        self.assertEqual(sum(role == 'upstream_coverage' for role, _ in runner.calls), 1)
        self.assertEqual(sum(role == 'upstream_pair_check' for role, _ in runner.calls), 2)
        pair = next(t for t in result['turns'] if t.get('upstream_pair_check'))
        self.assertEqual(pair['probe_target'], 'selection_retention')
        self.assertEqual(pair['upstream_pair_check']['status'], 'consistent')
        judge = next(p for role, p in runner.calls if role == 'field_attribution' and p['code'] == 'E7')
        self.assertEqual(judge['upstream_pair_checks'][0]['execution'], judge['execution'])
        self.assertIn('reranking_trace', {r['source'] for r in judge['scoped_records']})
        generation = next(p for role, p in runner.calls if role == 'field_attribution' and p['code'] == 'E12')
        self.assertIsNone(generation['upstream_matrix'])
        self.assertEqual(generation['upstream_pair_checks'], [])
        html = render_upstream_coverage(result)
        self.assertIn('Requirement coverage before and after reranking', html)
        self.assertIn('Not recorded for this execution', html)
        self.assertIn('consistent', html)

    def test_invalid_matrix_preserves_independent_field_checks(self):
        class InvalidCoverage(Runner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'upstream_coverage':
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Incomplete inspection'}])
                return super().call_json(role, prompt, payload, validator)
        with tempfile.TemporaryDirectory() as temp:
            result = engine.run_case(case(), InvalidCoverage(), temp, budget=3)
        self.assertTrue(result['diagnostics_partial'])
        self.assertEqual(result['failure_type_coverage']['E7']['result'], 'supported')
        self.assertEqual(next(iter(result['upstream_matrices'].values()))['status'], 'unavailable')

    def test_invalid_pair_preserves_probe_and_original_field_inspection(self):
        class InvalidPair(CoverageRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'upstream_pair_check':
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Invalid pair'}])
                return super().call_json(role, prompt, payload, validator)
        with tempfile.TemporaryDirectory() as temp:
            result = engine.run_case(case(), InvalidPair(), temp, budget=3)
        self.assertTrue(result['diagnostics_partial'])
        self.assertEqual(len(result['turns']), 3)
        pair = next(t['upstream_pair_check'] for t in result['turns'] if t.get('upstream_pair_check'))
        self.assertEqual(pair['status'], 'unavailable')
        self.assertEqual(result['failure_type_coverage']['E7']['result'], 'supported')

    def test_static_questions_lock_before_blinded_comparison_results(self):
        runner = CoverageRunner()
        with tempfile.TemporaryDirectory() as temp:
            engine.run_case(case(), runner, temp, strategy='static', budget=4)
        roles = [role for role, _ in runner.calls]
        self.assertLess(max(i for i, role in enumerate(roles) if role == 'question_generation'), roles.index('upstream_pair_check'))
        for role, payload in runner.calls:
            if role == 'question_generation':
                self.assertEqual(payload['previous_observations'], [])


if __name__ == '__main__':
    unittest.main()
