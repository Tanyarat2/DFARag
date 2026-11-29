"""Per-code citations and task answerability preserve valid independent reviews."""
import copy
import json
import unittest

from Question_generation.B2 import stage_adaptive as adaptive, evidence_guided as b2
from Question_generation.B2.type_review_contract import validate_item, recover_valid_items
from .test_b2_type_coverage import prepared_types, quotes


def item(code, pack, *, result='not_supported'):
    evidence = quotes(pack)
    review = {'status': 'supported', 'reason': 'A specific scoped comparison.', 'evidence': evidence,
        'finding': {'kind': 'failure_type_check', 'code': code, 'result': result, 'reason': 'A specific observed mechanism.'}}
    if code == 'E9':
        review['finding']['answerability_basis'] = 'not_established'
    return {'code': code, 'probe_ids': ['probe_1'], 'review': review}


class ReviewContractTests(unittest.TestCase):
    def setUp(self):
        self.pack = adaptive.stage_pack(prepared_types(), 'Generation', references=True)
        self.pack['evaluation_codes'] = ['E9', 'E10', 'E12', 'E13', 'E14', 'E15', 'E16']
        self.probes = [{'probe_id': 'probe_1', 'check_codes': list(self.pack['evaluation_codes'])}]

    def test_valid_items_survive_an_unrelated_invalid_batch_item(self):
        valid = item('E10', self.pack)
        valid['review']['evidence'] = [c for c in valid['review']['evidence']
                                       if c['chunk_id'].startswith(('original_answer:', 'selected_context:'))]
        invalid = item('E12', self.pack)
        invalid['review']['evidence'] = [invalid['review']['evidence'][0]]
        attempts = [{'raw': json.dumps({'assessments': [valid, invalid]})}]
        recovered, audit = recover_valid_items(attempts, self.pack, self.probes)
        self.assertEqual([v['code'] for v in recovered['assessments']], ['E10'])
        self.assertEqual(audit['E10']['accepted_from_attempt'], 1)
        self.assertIn('latest_validation_error', audit['E12'])
        self.assertEqual(len(attempts), 1)  # No requests or repaired citations manufactured.

    def test_newest_valid_item_is_preserved_and_duplicates_are_rejected(self):
        first = item('E10', self.pack)
        second = item('E10', self.pack, result='unknown')
        attempts = [{'raw': json.dumps({'assessments': [first]})}, {'raw': json.dumps({'assessments': [second]})}]
        recovered, audit = recover_valid_items(attempts, self.pack, self.probes)
        self.assertEqual(recovered['assessments'][0]['review']['finding']['result'], 'unknown')
        self.assertEqual(audit['E10']['accepted_from_attempt'], 2)
        recovered, _ = recover_valid_items([{'raw': json.dumps({'assessments': [first, second]})}], self.pack, self.probes)
        self.assertEqual(recovered['assessments'], [])

    def test_not_applicable_number_check_does_not_need_artificial_gold_quotes(self):
        value = item('E16', self.pack, result='not_applicable')
        value['review']['evidence'] = [c for c in value['review']['evidence'] if c['chunk_id'].startswith('original_answer:')]
        validate_item(value, self.pack, self.probes)
        value['review']['finding']['result'] = 'not_supported'
        with self.assertRaises(ValueError):
            validate_item(value, self.pack, self.probes)

    def test_task_relative_e9_requires_reference_metadata_and_original_answer_evidence(self):
        pack = {**self.pack, 'reference_answerability': 'UNANSWERABLE'}
        value = item('E9', pack, result='supported')
        value['review']['finding']['answerability_basis'] = 'task_unanswerable'
        validate_item(value, pack, self.probes)
        with self.assertRaisesRegex(ValueError, 'UNANSWERABLE'):
            validate_item(value, {**pack, 'reference_answerability': 'ANSWERABLE'}, self.probes)
        value['review']['evidence'] = [c for c in value['review']['evidence'] if not c['chunk_id'].startswith('original_answer:')]
        with self.assertRaises(ValueError):
            validate_item(value, pack, self.probes)

    def test_blind_screen_cannot_resolve_a_claim_comparison_with_only_a_question_quote(self):
        payload = adaptive.stage_pack(prepared_types(), 'Generation')
        payload['unavailable_checks'] = adaptive.unavailable_checks(prepared_types(), 'Generation')
        value = {'checks': [{'code': c, 'status': 'unavailable' if c == 'E11' else 'resolved',
            'basis': 'missing_records' if c == 'E11' else 'comparison', 'reason': 'Comparison inspected.', 'next_check': '',
            'evidence': [] if c == 'E11' else [quotes(payload)[0]]} for c in payload['codes']]}
        with self.assertRaisesRegex(ValueError, 'missing:'):
            adaptive.validate_screen(value, payload, {'abstained': False})


if __name__ == '__main__':
    unittest.main()
