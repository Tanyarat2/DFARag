"""Offline regressions for audit Problems 1, 3 and 4; no E12-policy changes."""
import copy
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..api.multiturn_runner import load_recovery_cache
from ..data.multiturn import build_mtrag_case_input, load_mtrag_cases
from ..evidence.answer_provenance import (normalize_answer_sources, apply_claim_judgments,
    generator_passages, map_answer_sources)
from ..evidence.claim_types import claim_type, availability_evidence
from ..evidence.fact_map import catalog, normalize_facts, normalize_trace, retrieval_from_trace
from ..evidence.generation_claims import findings_from_claims
from ..evidence.history_evidence import guard_generation, target_fingerprint
from ..pipeline.staged import normalize_generation
from ..validation.validator import reranking_document_metrics
from .test_offline_reliability import Replies
from .test_clarification_exclusion import saved_pilot_cases
from .test_history_evidence import record, citation
from tests.test_multiturn_classification import row, CASH

ABSENCE = 'Specific information about cash flow is not provided in the retrieved evidence.'
INVENTED = 'Acme opened a moon base in 2030.'
ADVICE = 'If using a specific database or tool, consult its documentation for query structure and execution steps.'
ROOT = Path(__file__).resolve().parents[3]


def fixture(answer=ABSENCE, location='absent'):
    r = row()
    r.update(turn=1, dataset_turn=1, history=[], question='What was Acme cash flow?', answer=answer)
    r.pop('conversation')
    r['gold_documents'] = [dict(id='cash', text=CASH)]
    if location not in ('generator', 'retrieval'):
        r['retrieved_documents'][1] = dict(id='other-cash', text='Unrelated material.', retrieval_rank=2)
    selected = (0, 2, 3, 4, 5) if location == 'retrieval' else (0, 1, 2, 3, 4)
    r['selected_passages'] = [copy.deepcopy(r['retrieved_documents'][i]) for i in selected]
    r['contexts'] = [p['text'] for p in r['selected_passages']]
    if location == 'indexed':
        r['indexed_reference_chunks'] = [dict(id='cash', text=CASH)]
    c = build_mtrag_case_input(r)
    f = normalize_facts({'facts': [dict(fact_id='cash', requirement='Cash flow amount', source_status='supported',
        expected_answer=CASH, supporting_text=CASH, source_refs=['S:cash'], reason='Explicit requested amount.')]}, c)
    t = normalize_trace({'traces': [dict(fact_id='cash', **{stage:dict(
        status='unknown' if stage == 'indexed' and location == 'absent' else 'missing',
        reason='The saved collection does not establish this amount.', matches=[])
        for stage in ('indexed', 'retrieval', 'generator')})]}, c, f)
    return c, f, t


def source_map(c, quotes, *, contradiction=False):
    claims = []
    for index, quote in enumerate(quotes):
        claims.append(dict(claim_id=f'c{index}', claim=quote, answer_quote=quote, occurrence=0,
            source_status='contradicted' if contradiction and index == 0 else 'not_found',
            source_matches=[], contradicting_matches=[dict(ref='G:cash', quote=CASH)] if contradiction and index == 0 else [],
            inspected_refs=list(catalog(c, 'GH')), reason='Actual saved input inspected.'))
    return normalize_answer_sources(dict(claims=claims, reason='Atomic span/source inspection.'), c)


def judgment(c, ident, *, changed=False):
    passage = next((key for key, value in generator_passages(c).items()
                    if value['ref'] == 'G:cash' and CASH in value['quote']), None)
    return dict(claim_id=ident, application='misapplied' if changed else 'unknown',
        question_relation='answers_request', fact_ids=['cash'], counterevidence=[passage] if changed else [],
        mismatch='The input provides the cash-flow amount but the answer denies its availability.' if changed else None,
        question_mismatch=None, reason='Actual supplied amount contradicts the denial.' if changed else 'No positive source establishes the assertion.',
        comparison=dict(source_meaning=CASH if changed else None, answer_meaning='The target answer assertion.',
            source_passages=[passage] if changed else [], verdict='changed' if changed else 'not_established',
            changed_dimensions=['negation'] if changed else [], explanation='Cash flow was supplied, not absent.' if changed else 'No identifiable positive source.',
            requested_relationship='Acme cash-flow amount', target_scope_doc_ids=[],
            answer_relation=dict(subject='cash flow information', relation='is', object='not supplied', time=None),
            source_relations=[dict(subject='Cash flow', relation='was', object='$12 million', time=None,
                                   passages=[passage])] if changed else [], question_premise_quote=None))


def assess(c, f, t, quotes, *, changed=False):
    provenance = source_map(c, quotes, contradiction=changed)
    assert not provenance['validation_errors'], provenance['validation_errors']
    raw = dict(claims=[judgment(c, f'c{i}', changed=changed and i == 0) for i in range(len(quotes))], omissions=[])
    converted, errors = apply_claim_judgments(raw, provenance, c, t, require_comparison=True, require_relationships=True)
    findings, downstream, assessments, _ = findings_from_claims(converted, c, f, t)
    return findings, errors + downstream, assessments, converted


class ConfirmedFixTests(unittest.TestCase):
    def setUp(self):
        for name, target in (('connect', socket.socket), ('create_connection', socket)):
            block = patch.object(target, name, side_effect=AssertionError('Offline tests forbid network'))
            block.start(); self.addCleanup(block.stop)

    def test_correct_absence_acknowledgement_is_not_fabrication(self):
        c, f, t = fixture()
        findings, errors, assessments, _ = assess(c, f, t, [ABSENCE])
        self.assertFalse(errors)
        self.assertEqual(findings, [])
        self.assertEqual(assessments[0]['claim_type'], 'evidence_availability')
        self.assertEqual(assessments[0]['relation'], 'unknown')
        self.assertIn('availability_review', assessments[0])

    def test_false_absence_has_actual_generator_counterevidence_and_e13(self):
        c, f, t = fixture(location='generator')
        findings, errors, _, _ = assess(c, f, t, [ABSENCE], changed=True)
        self.assertFalse(errors)
        self.assertEqual([x['code'] for x in findings], ['E13'])
        self.assertTrue(any(e.get('quote') == CASH and e['source'] == 'generation_context'
                            for e in findings[0]['evidence']))

    def test_retrieval_only_support_does_not_become_generator_evidence(self):
        c, f, t = fixture(location='retrieval')
        findings, errors, assessments, _ = assess(c, f, t, [ABSENCE])
        self.assertFalse(errors); self.assertFalse(findings)
        review = assessments[0]['availability_review']['requirements'][0]
        self.assertEqual(review['retrieval']['status'], 'present')
        self.assertEqual(review['generator']['status'], 'missing')
        self.assertTrue(reranking_document_metrics(c)['e7_failure'])

    def test_indexed_miss_uses_existing_e4_rule_not_e10_conversion(self):
        c, f, t = fixture(location='indexed')
        findings, errors, _, _ = assess(c, f, t, [ABSENCE])
        self.assertFalse(errors); self.assertFalse(findings)
        self.assertEqual(retrieval_from_trace(c, f, t)['e4_status'], 'failure')

    def test_unestablished_index_support_remains_unknown_not_e4(self):
        c, f, t = fixture()
        self.assertEqual(retrieval_from_trace(c, f, t)['e4_status'], 'unknown')
        findings, errors, _, _ = assess(c, f, t, [ABSENCE])
        self.assertFalse(errors); self.assertFalse(findings)

    def test_identifiable_fabricated_world_fact_still_produces_e10(self):
        c, f, t = fixture(INVENTED)
        findings, errors, _, _ = assess(c, f, t, [INVENTED])
        self.assertFalse(errors)
        self.assertEqual([x['code'] for x in findings], ['E10'])
        self.assertEqual(findings[0]['answer_quote'], INVENTED)

    def test_generic_documentation_advice_is_not_fabrication(self):
        c, f, t = fixture(ADVICE)
        findings, errors, assessments, _ = assess(c, f, t, [ADVICE])
        self.assertFalse(errors); self.assertFalse(findings)
        self.assertEqual(assessments[0]['claim_type'], 'generic_advice')

    def test_disclaimer_does_not_hide_a_separate_fabricated_detail(self):
        c, f, t = fixture(ABSENCE + ' ' + INVENTED)
        findings, errors, _, _ = assess(c, f, t, [ABSENCE, INVENTED])
        self.assertFalse(errors)
        self.assertEqual([x['answer_quote'] for x in findings], [INVENTED])

    def test_advice_does_not_hide_a_separate_fabricated_detail(self):
        c, f, t = fixture(ADVICE + ' ' + INVENTED)
        findings, errors, _, _ = assess(c, f, t, [ADVICE, INVENTED])
        self.assertFalse(errors)
        self.assertEqual([x['answer_quote'] for x in findings], [INVENTED])

    def test_common_absence_wordings_are_not_automatically_world_fabrications(self):
        for quote in ('No cash flow information is provided.',
                      'The retrieved documents do not contain the cash-flow amount.',
                      'The selected passages do not provide the price.',
                      'Information about cash flow is unavailable.'):
            with self.subTest(quote=quote):
                c, f, t = fixture(quote)
                findings, errors, assessed, _ = assess(c, f, t, [quote])
                self.assertFalse(errors); self.assertFalse(findings)
                self.assertEqual(assessed[0]['claim_type'], 'evidence_availability')

    def test_false_disclaimer_and_fabrication_can_have_independent_labels(self):
        c, f, t = fixture(ABSENCE + ' ' + INVENTED, location='generator')
        findings, errors, _, _ = assess(c, f, t, [ABSENCE, INVENTED], changed=True)
        self.assertFalse(errors)
        self.assertEqual([x['code'] for x in findings], ['E13', 'E10'])

    def test_incomplete_allowed_input_cannot_establish_fabrication(self):
        c, f, t = fixture(INVENTED)
        c['trace_status']['generation_context'] = 'partial'
        provenance = source_map(c, [INVENTED])
        self.assertTrue(provenance['validation_errors'])

    def test_direct_claim_conversion_cannot_bypass_nonfactual_guard(self):
        c, f, t = fixture(ABSENCE)
        raw = dict(claims=[dict(answer_quote=ABSENCE, relation='unsupported', fact_ids=['cash'],
            source_matches=[], mismatch=None, reason='Source absent.')], omissions=[])
        findings, errors, assessments, _ = findings_from_claims(raw, c, f, t)
        self.assertFalse(findings); self.assertFalse(errors)
        self.assertEqual(assessments[0]['relation'], 'unknown')

    def test_claim_types_do_not_blanket_exempt_advice_with_factual_content(self):
        self.assertEqual(claim_type('Consult the documentation because every SQL query returns 18 rows.'), 'world_fact')
        self.assertEqual(claim_type('The query always returns 18 rows.', 'generic_advice'), 'unresolved')
        self.assertEqual(claim_type('No planets exist.'), 'world_fact')

    def test_single_turn_e10_path_remains_compatible(self):
        c, f, t = fixture(ABSENCE)
        c['pipeline_metadata'].pop('history_evidence_policy')
        findings, errors, _, _ = assess(c, f, t, [ABSENCE])
        self.assertFalse(errors)
        self.assertEqual([x['code'] for x in findings], ['E10'])

    def test_evaluator_availability_records_cannot_be_selected_as_generator_sources(self):
        c, _, _ = fixture(location='retrieval')
        extra = availability_evidence(c)
        self.assertIn('R:cash', extra['initial_retrieval'])
        self.assertNotIn('G:cash', catalog(c, 'GH'))
        claim = source_map(c, [ABSENCE])['claims'][0]
        claim.update(source_status='matched', source_matches=[dict(ref='R:cash', quote=CASH)])
        self.assertTrue(normalize_answer_sources({'claims': [claim]}, c)['validation_errors'])

    def test_source_prompt_includes_claim_types_and_separate_availability_sets(self):
        c, _, _ = fixture(location='retrieval')
        initial = dict(claims=[dict(source_map(c, [ABSENCE])['claims'][0])], reason='Saved source map.')
        runner = Replies([initial])
        map_answer_sources(runner, c, 1)
        request = runner.requests[0]
        self.assertIn('AVAILABILITY REVIEW ONLY', request['prompt'])
        self.assertIn('R:cash', request['prompt'])
        self.assertIn('claim_type', request['response_schema']['schema']['properties']['claims']['items']['required'])

    def test_same_label_aggregation_preserves_each_claim_evidence(self):
        other = 'Acme paid a dividend of $999 million.'
        c, f, t = fixture(INVENTED + ' ' + other)
        _, errors, _, converted = assess(c, f, t, [INVENTED, other])
        self.assertFalse(errors)
        converted.update(reason='Two independent unsupported factual assertions.', primary_failure=None,
            requirements=[dict(fact_id='cash', response_behavior='unknown', acknowledged_limitation=False,
                               answer_assertion=c['original_rag_answer'], limitation_quote=None)])
        original = copy.deepcopy(converted)
        result = normalize_generation(converted, c, f, t)
        self.assertFalse(result['validation_errors'])
        self.assertEqual(converted, original)
        findings = result['linked_findings']
        self.assertEqual(len(findings), 2)
        for finding, quote in zip(findings, (INVENTED, other)):
            self.assertEqual([e['quote'] for e in finding['evidence'] if e['source']=='original_rag_answer'], [quote])
        self.assertEqual([e['quote'] for e in result['checks']['E10']['evidence']
                          if e['source']=='original_rag_answer'], [INVENTED, other])
        self.assertIsNot(findings[0]['evidence'], result['checks']['E10']['evidence'])

    def test_multi_label_aggregation_keeps_claim_identifiers_and_citations(self):
        c, f, t = fixture(ABSENCE + ' ' + INVENTED, location='generator')
        _, errors, _, converted = assess(c, f, t, [ABSENCE, INVENTED], changed=True)
        self.assertFalse(errors)
        converted.update(reason='Independent denial and invented assertion.', primary_failure=None,
            requirements=[dict(fact_id='cash', response_behavior='unknown', acknowledged_limitation=False,
                               answer_assertion=c['original_rag_answer'], limitation_quote=None)])
        result = normalize_generation(converted, c, f, t)
        self.assertFalse(result['validation_errors'])
        self.assertEqual([(x['claim_id'],x['code']) for x in result['linked_findings']], [('c0','E13'),('c1','E10')])
        self.assertTrue(all(x['evidence'] for x in result['linked_findings']))

    def test_unexposed_assistant_misinformation_cannot_support_generation_labels(self):
        for code in ('E12','E13','E14','E15','E16'):
            c = build_mtrag_case_input(record('not_exposed'))
            quoted = dict(source='generation_history', item_id='history_assistant_1', quote='Revenue was 80 million dollars.')
            raw = {'checks': {code: dict(status='defect', reason='Unsupported historical premise.', evidence=[quoted])}}
            guard_generation(raw, c)
            self.assertEqual(raw['checks'][code]['status'], 'unknown')
            self.assertNotIn('H:history_assistant_1', catalog(c,'H'))

    def test_other_methods_with_unknown_exposure_are_not_assigned_vector_behavior(self):
        for method in ('HippoRag','Raptor','SelfRAG'):
            r = row(); r['method'] = method
            c = build_mtrag_case_input(r)
            self.assertEqual(c['history_evidence']['counts']['unknown'], 2)
            self.assertEqual(c['generation_history'], [])

    def test_exposure_change_invalidates_recovery(self):
        old = build_mtrag_case_input(record('exposed'))
        new = build_mtrag_case_input(record('not_exposed'))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); (p/'classifier_inputs.json').write_text(json.dumps([old]))
            with self.assertRaisesRegex(ValueError, 'unchanged target/execution'):
                load_recovery_cache(p,[new])

    def test_saved_predator_disclaimer_and_select_advice_no_longer_become_e10(self):
        path = ROOT/'result/error_classification/mtrag_cost_validation10_JEV_20261124_01/run/predictions_by_query.json'
        saved = json.loads(path.read_text()); cases = saved_pilot_cases()
        for ident, claim_id in [('Vector:0208bf26ec357a803445290fa88a2e9e#4','c4'),
                                ('Vector:1c041ce47a81941c26899fdf08bde961#1','c6')]:
            with self.subTest(case_id=ident):
                result = saved[ident]; c = cases[ident]
                source = next(x for x in result['answer_source_map']['claims'] if x['claim_id']==claim_id)
                provenance = normalize_answer_sources({'claims':[source]},c)
                # A single-claim test may leave unrelated marker coverage gaps;
                # valid_source_claims still preserves this independently valid span.
                raw_claim = next(x for a in reversed(result['stage_audit'])
                    if a['stage'].startswith('staged_generation_claim') and isinstance(a.get('output'),dict)
                    for x in a['output'].get('claims',[]) if x['claim_id']==claim_id)
                raw = dict(claims=[raw_claim],omissions=[]); original = copy.deepcopy(raw)
                combined, errors = apply_claim_judgments(raw,provenance,c,result['fact_stage_trace'],
                    require_comparison=True,require_relationships=True)
                found, downstream, assessed, _ = findings_from_claims(combined,c,result['essential_fact_map'],result['fact_stage_trace'])
                self.assertFalse(errors+downstream)
                self.assertEqual(found,[])
                self.assertEqual(assessed[0]['relation'],'unknown')
                self.assertEqual(raw,original)

    def test_saved_predator_findings_keep_world_claims_and_individual_evidence(self):
        path = ROOT/'result/error_classification/mtrag_cost_validation10_JEV_20261124_01/run/predictions_by_query.json'
        ident = 'Vector:0208bf26ec357a803445290fa88a2e9e#4'
        old = json.loads(path.read_text())[ident]; c = saved_pilot_cases()[ident]
        raw = dict(claims=old['generation_claim_assessment']['claims'],omissions=[],primary_failure=None,
            reason='Read-only saved-claim regression fixture.',requirements=[dict(fact_id='fact_1',
                response_behavior='unknown',acknowledged_limitation=False,answer_assertion=c['original_rag_answer'],limitation_quote=None)])
        result = normalize_generation(raw,c,old['essential_fact_map'],old['fact_stage_trace'])
        self.assertFalse(result['validation_errors'])
        self.assertEqual([f['claim_id'] for f in result['linked_findings']],['c1','c2','c3'])
        for finding in result['linked_findings']:
            self.assertEqual([e['quote'] for e in finding['evidence'] if e['source']=='original_rag_answer'],[finding['answer_quote']])

    def test_nonfactual_source_type_does_not_erase_ordinary_single_turn_behavior(self):
        c, f, t = fixture(ADVICE)
        c['pipeline_metadata'].pop('history_evidence_policy')
        found, errors, _, _ = assess(c,f,t,[ADVICE])
        self.assertFalse(errors)
        self.assertEqual([x['code'] for x in found],['E10'])


if __name__ == '__main__':
    unittest.main()
