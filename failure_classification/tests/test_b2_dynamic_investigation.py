"""Adaptive follow-ups test competing explanations before positive E6 attribution."""
import copy
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2 import evidence_only as engine, dynamic_investigation as investigate
from Question_generation.B2 import evidence_guided as b2
from Question_generation.B2.observed_attribution import field_pack, prepare_observed, validate_attribution, RULES
from .test_b2_evidence_only import Runner, case, row, response


class InvestigatingRunner(Runner):
    def __init__(self, outcome='other_requirement', repeat=False):
        super().__init__()
        self.outcome, self.repeat = outcome, repeat

    def call_json(self, role, prompt, payload, validator):
        if role == 'hypothesis_review' and payload['stage'] == 'Retrieval':
            self.calls.append((role, copy.deepcopy(payload)))
            counter = [p['probe_id'] for p in payload['dialogue'] if p['probe_target'] == 'meaning_countercheck']
            keys = list(payload['citation_catalog'])
            value = {'hypotheses': [{'code': code,
                'state': 'open' if not counter and code == 'E6' else 'ruled_out'
                    if code == 'E6' and self.outcome != 'different_meaning' else 'evidence_sufficient',
                'reason': 'Test whether this is another required aspect or actually a different meaning.', 'evidence_ids': keys}
                for code in payload['eligible_codes']],
                'next_check': {'target': 'meaning_countercheck', 'requirement_ids': ['R1'],
                    'record_ids': [next(r['chunk_id'] for r in payload['scoped_records'] if r['source'] == 'retrieved_candidates')],
                    'comparison': 'other_requirement', 'goal': 'Check whether the suspected mismatch actually supports another requirement.'}
                    if not counter or self.repeat else None,
                'e6_contrast': {'outcome': self.outcome if counter else 'untested',
                    'reason': 'The source comparison tests the alternative explanation.',
                    'evidence_ids': keys if counter else [], 'counterprobe_ids': counter,
                    'candidate_ids': [r['chunk_id'] for r in payload['scoped_records'] if r['source'] == 'retrieved_candidates'
                                      and not r['chunk_id'].endswith(':__inventory__')][:1],
                    'alternatives': [{'kind': kind, 'state': 'ruled_out' if counter and self.outcome == 'different_meaning'
                                      else 'supported' if counter and kind == 'other_requirement' else 'unknown',
                        'reason': 'The original question and candidate establish the comparison.',
                        'evidence_ids': keys if counter else []} for kind in investigate.ALTERNATIVES]},
                'stop_reason': '' if not counter or self.repeat else 'The decisive comparison is complete.'}
            validator(value)
            return value
        if role == 'field_attribution' and payload['code'] == 'E6':
            self.calls.append((role, copy.deepcopy(payload)))
            positive = self.outcome == 'different_meaning' and payload['e6_contrast_confirmed']
            value = response(payload, payload['citation_catalog'], 'supported' if positive else 'not_supported',
                statuses=['met'] * len(RULES['E6']) if positive else ['met', 'not_met', 'not_met'])
            validator(value)
            return value
        return super().call_json(role, prompt, payload, validator)


class DynamicInvestigationTests(unittest.TestCase):
    def test_next_question_comes_from_the_previous_comparison_gap(self):
        runner = InvestigatingRunner()
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=6)
        counters = [t for t in record['turns'] if t['probe_target'] == 'meaning_countercheck']
        self.assertEqual(len(counters), 1)
        self.assertIn('supports another requirement', counters[0]['investigation_goal'])
        planning = [p for role, p in runner.calls if role == 'question_generation'
                    and p.get('required_probe_target') == 'meaning_countercheck']
        self.assertTrue(planning)
        self.assertEqual(planning[0]['investigation_next']['comparison'], 'other_requirement')
        self.assertTrue(planning[0]['previous_observations'])
        self.assertFalse(planning[0]['allow_stop'])
        with self.assertRaises(ValueError):
            engine.validate_plan({'stop': True, 'reason': 'Ignore unresolved comparisons.'}, planning[0])
        self.assertEqual(record['failure_type_coverage']['E6']['result'], 'not_supported')

    def test_repeating_the_same_comparison_stops_without_inventing_resolution(self):
        runner = InvestigatingRunner(repeat=True)
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=9)
        self.assertEqual(sum(t['probe_target'] == 'meaning_countercheck' for t in record['turns']), 1)
        review = record['investigations']['Retrieval']
        self.assertTrue(review['stalled'])
        self.assertIsNone(review['next_check'])
        self.assertIn('No progress', review['stop_reason'])

    def test_cap_preserves_an_unresolved_investigation(self):
        runner = InvestigatingRunner()
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), runner, temp, budget=3)
        self.assertEqual(len(record['turns']), 3)
        self.assertEqual(record['interview_stop_reason'], 'question_budget_reached')
        self.assertIsNotNone(record['investigations']['Retrieval']['next_check'])
        self.assertTrue(record['diagnostics_partial'])
        payload = next(p for role, p in runner.calls if role == 'field_attribution' and p['code'] == 'E6')
        self.assertFalse(payload['e6_contrast_confirmed'])

    def test_incomplete_countercheck_cannot_support_a_positive_e6(self):
        pack = field_pack(case(), 'E6')
        catalog = engine.citation_catalog(pack['scoped_records'])
        value = response(pack, catalog, 'supported', statuses=['met'] * len(RULES['E6']))
        with self.assertRaisesRegex(ValueError, 'completed matching-execution meaning countercheck'):
            validate_attribution(value, pack, catalog, set())

    def test_a_genuine_different_meaning_can_still_be_supported_after_investigation(self):
        original = row()
        original.update(question='What annual deposit interest rate does the bank offer?',
            answer='Its annual deposit rate is 4%.',
            original_retrieved_candidates=[{'id': 'river', 'text': 'The river bank eroded during the flood.'}],
            contexts=['The river bank eroded during the flood.'],
            selected_passages=[{'id': 'river', 'text': 'The river bank eroded during the flood.'}],
            trace_status={'retrieved_candidates': 'complete: original candidate list'})
        original['generation_trace']['turn'].update(question=original['question'], answer=original['answer'],
                                                    passages=original['selected_passages'])

        class DifferentMeaning(InvestigatingRunner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'requirement_extraction':
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = {'turn_intent': {'function': 'information_request', 'response_action': 'Report the financial deposit rate.',
                        'current_quote': payload['question'], 'history_anchor': None}, 'requirements': [{
                        'id': 'R1', 'information_need': 'Annual financial deposit rate.',
                        'anchor': {'source': 'question', 'history_index': None, 'quote': payload['question']}}]}
                    validator(value)
                    return value
                if role == 'field_attribution' and payload['code'] != 'E6':
                    self.calls.append((role, copy.deepcopy(payload)))
                    value = response(payload, payload['citation_catalog'])
                    validator(value)
                    return value
                return super().call_json(role, prompt, payload, validator)

        runner = DifferentMeaning(outcome='different_meaning')
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(prepare_observed(original), runner, temp, budget=6)
        self.assertEqual(record['failure_type_coverage']['E6']['result'], 'supported')
        self.assertEqual(record['investigations']['Retrieval']['e6_contrast']['outcome'], 'different_meaning')
        self.assertTrue(record['investigations']['Retrieval']['e6_source_evidence'])
        payload = next(p for role, p in runner.calls if role == 'hypothesis_review' and p['stage'] == 'Retrieval'
                       and any(t['probe_target'] == 'meaning_countercheck' for t in p['dialogue']))
        review = {k: copy.deepcopy(record['investigations']['Retrieval'][k])
                  for k in ('hypotheses', 'next_check', 'e6_contrast', 'stop_reason')}
        investigate.validate_review(review, payload)
        review['e6_contrast']['alternatives'][0]['state'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'competing explanation'):
            investigate.validate_review(review, payload)

    def test_positive_label_cannot_switch_to_an_untested_candidate(self):
        pack = field_pack(case(), 'E6')
        catalog = engine.citation_catalog(pack['scoped_records'])
        records = [r['chunk_id'] for r in pack['scoped_records'] if r['source'] == 'retrieved_candidates'
                   and not r['chunk_id'].endswith(':__inventory__')]
        pack.update(e6_contrast_confirmed=True, e6_confirmed_candidate_ids=[records[0]])
        value = response(pack, catalog, 'supported', statuses=['met'] * len(RULES['E6']))
        other = [cid for cid, q in catalog.items() if q['chunk_id'] == records[1]]
        for check in value['checks']:
            check['citation_ids'] = other
        with self.assertRaisesRegex(ValueError, 'candidate actually confirmed'):
            validate_attribution(value, pack, catalog, set())

    def test_static_investigation_results_never_feed_locked_question_planning(self):
        runner = InvestigatingRunner()
        with tempfile.TemporaryDirectory() as temp:
            engine.run_case(case(), runner, temp, strategy='static', budget=6)
        roles = [role for role, _ in runner.calls]
        self.assertLess(max(i for i, r in enumerate(roles) if r == 'question_generation'), roles.index('hypothesis_review'))
        for role, payload in runner.calls:
            if role == 'question_generation':
                self.assertEqual(payload['investigation_states'], {})
                self.assertEqual(payload['previous_observations'], [])
                self.assertIsNone(payload['investigation_next'])

    def test_failed_hypothesis_review_preserves_the_answer_and_attempts_one_countercheck(self):
        class InvalidReview(Runner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'hypothesis_review' and payload['stage'] == 'Retrieval':
                    self.calls.append((role, copy.deepcopy(payload)))
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Malformed review'}])
                return super().call_json(role, prompt, payload, validator)
        with tempfile.TemporaryDirectory() as temp:
            record = engine.run_case(case(), InvalidReview(), temp, budget=8)
            self.assertTrue(list(Path(temp).glob('*investigation_failure.json')))
        self.assertEqual(sum(t['probe_target'] == 'meaning_countercheck' for t in record['turns']), 1)
        self.assertTrue(record['turns'])
        self.assertFalse(investigate.e6_evidence(record, record['investigations']['Retrieval']['execution'])['confirmed'])

    def test_confirmed_contrast_cannot_be_borrowed_from_a_different_execution(self):
        record = {'investigations': {'Retrieval': {'execution': 'later:one',
            'e6_contrast': {'outcome': 'different_meaning', 'reason': 'Scoped comparison.',
                            'counterprobe_ids': ['probe_1'], 'evidence_ids': []}}}}
        self.assertFalse(investigate.e6_evidence(record, 'original_saved_records')['confirmed'])

    def test_oldest_unresolved_stage_is_not_starved_by_new_generation_gaps(self):
        generation = {'stage': 'Generation', 'next_check': {'goal': 'new generation gap'}}
        retrieval = {'stage': 'Retrieval', 'next_check': {'goal': 'older meaning contrast'}}
        record = {'investigations': {'Generation': generation, 'Retrieval': retrieval},
                  'investigation_history': [{'stage': 'Generation'}, {'stage': 'Retrieval'}, {'stage': 'Generation'}]}
        self.assertIs(investigate.pending_comparison(record), retrieval)
