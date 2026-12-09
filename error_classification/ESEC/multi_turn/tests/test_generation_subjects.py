"""mt_v1 unverified-subject fix: offline, synthetic data only."""
import unittest
from unittest.mock import patch

from error_classification.evidence_staged_method.evidence import answer_provenance as ap
from error_classification.evidence_staged_method.evidence.history_evidence import POLICY as HISTORY_POLICY
from error_classification.ESEC.multi_turn import generation as cs

PASSAGES = {'p1': {'ref': 'G:doc-1'}}
RECORDS = {'G:doc-1': {'quote': 'A buyer who pays cash may get a small discount from the dealer.'}}
MT_CASE = {'pipeline_metadata': {'history_evidence_policy': HISTORY_POLICY}}


def judgment(subject):
    return {'claim_id': 'c1', 'comparison': {'verdict': 'equivalent', 'changed_dimensions': [],
            'source_relations': [{'subject': subject, 'relation': 'may get', 'object': 'discount',
                                  'time': None, 'passages': ['p1']}]}}


class SubjectTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(cs, 'catalog', lambda case, prefix: RECORDS)
        patcher.start(); self.addCleanup(patcher.stop)

    def test_verbatim_subject_kept(self):
        fixed, nulled = cs.null_unverified_subjects(judgment('a buyer'), PASSAGES, MT_CASE)
        self.assertEqual(fixed['comparison']['source_relations'][0]['subject'], 'a buyer')
        self.assertEqual(nulled, [])

    def test_generic_subject_nulled_and_recorded(self):
        original = judgment('you')
        fixed, nulled = cs.null_unverified_subjects(original, PASSAGES, MT_CASE)
        self.assertIsNone(fixed['comparison']['source_relations'][0]['subject'])
        self.assertEqual(nulled, [{'subject': 'you', 'passages': ['p1']}])
        self.assertEqual(original['comparison']['source_relations'][0]['subject'], 'you')  # input untouched
        self.assertEqual(fixed['comparison']['verdict'], 'equivalent')

    def test_wrapper_only_for_multiturn(self):
        seen = []
        def frozen(j, passages, **kwargs):
            seen.append(j['comparison']['source_relations'][0]['subject'])
            return dict(j['comparison']), [], []
        with patch.dict(cs._FROZEN_SUBJECT, validate_meaning_comparison=frozen):
            comparison, _, _ = cs.validate_meaning_comparison(judgment('you'), PASSAGES, case=MT_CASE)
            cs.validate_meaning_comparison(judgment('you'), PASSAGES, case={'pipeline_metadata': {}})
            cs.validate_meaning_comparison(judgment('you'), PASSAGES, case=MT_CASE, evidence_roles=[])
        self.assertEqual(seen, [None, 'you', 'you'])
        self.assertEqual(comparison['mt_v1_unverified_subjects'][0]['subject'], 'you')

    def test_bad_passage_ids_left_to_frozen_validator(self):
        j = judgment('you'); j['comparison']['source_relations'][0]['passages'] = ['missing']
        fixed, nulled = cs.null_unverified_subjects(j, PASSAGES, MT_CASE)
        self.assertEqual(nulled, [])
        self.assertEqual(fixed['comparison']['source_relations'][0]['subject'], 'you')

    def test_install_patches_module(self):
        cs.install_subjects()
        self.assertIs(ap.validate_meaning_comparison, cs.validate_meaning_comparison)


if __name__ == '__main__':
    unittest.main()
