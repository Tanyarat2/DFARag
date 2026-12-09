"""B0 / B0+B1 / B0+B2 for MESEC (synthetic data only)."""
import json
import tempfile
import unittest
from pathlib import Path

from error_classification.ESEC.multi_turn import conditions as K

B1 = {'subquestions': [{'id': 's1', 'question': 'What is X?', 'type': 'core'}],
      'xie_coverage': {'sub_questions_with_types': [{'sub_question': 'What is X?', 'type': 'core', 'covered': True}]}}


class Recorder:
    def __init__(self):
        self.prompts, self.api_calls = [], 0
    def ask_json(self, **r):
        self.prompts.append((r['stage'], r['prompt']))
        return {'ok': True}
    def request_hash(self, **r):
        return 'h:' + r['prompt']


class ConditionTests(unittest.TestCase):
    def tearDown(self):
        K.configure('B0')

    def test_b0_runner_unchanged(self):
        K.configure('B0')
        rec = Recorder()
        self.assertIs(K.wrap_for_case(rec, 'c#1'), rec)

    def test_b1_block_only_on_eligible_stages(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'p.json'
            f.write_text(json.dumps({'c#1': B1}))
            K.configure('B1', f)
        rec = Recorder()
        w = K.wrap_for_case(rec, 'c#1')
        for stage in ('staged_fact_trace_v1_1', 'staged_retrieval_v1_1', 'staged_generation_coverage_v1_1_1',
                      'multiturn_information_need_v1_1', 'staged_fact_map_v1_1', 'e9_gold_answer_v2_1'):
            w.ask_json(stage=stage, prompt='P')
        changed = {s for s, p in rec.prompts if p != 'P'}
        self.assertEqual(changed, {'staged_fact_trace_v1_1', 'staged_retrieval_v1_1', 'staged_generation_coverage_v1_1_1'})
        U, _ = K._adapter()
        self.assertIn(U.ADVISORY_MARKER, rec.prompts[0][1])
        self.assertIn('What is X?', rec.prompts[0][1])
        self.assertIs(K.wrap_for_case(rec, 'other#2'), rec)        # turn without a packet = B0

    def test_request_hash_carries_condition(self):
        K.STATE.update(condition='B1', packages={'c#1': B1}, source='x')
        rec = Recorder()
        w = K.wrap_for_case(rec, 'c#1')
        self.assertNotEqual(w.request_hash(stage='staged_generation_claim_checkpoint_v2', prompt='P'),
                            rec.request_hash(stage='staged_generation_claim_checkpoint_v2', prompt='P'))

    def test_attributes_forwarded(self):
        K.STATE.update(condition='B1', packages={'c#1': B1}, source='x')
        rec = Recorder()
        w = K.wrap_for_case(rec, 'c#1')
        w.history_evidence_fingerprint = 'fp'
        self.assertEqual(rec.history_evidence_fingerprint, 'fp')
        self.assertEqual(w.api_calls, 0)

    def test_rejects_gold_labels_and_wrong_fields(self):
        with self.assertRaises(ValueError):
            K.check_packet(dict(B1, probe_observations=[]), 'B1')
        bad = json.loads(json.dumps(B1))
        bad['xie_coverage']['gold_answer'] = 'secret'
        with self.assertRaises(ValueError):
            K.check_packet(bad, 'B1')
        with self.assertRaises(Exception):
            K.check_packet(B1, 'B2')                          # B2 needs probe observations (B2_SCHEMA)

    def test_b0_takes_no_evidence(self):
        with self.assertRaises(ValueError):
            K.configure('B0', 'x.json')
        with self.assertRaises(ValueError):
            K.configure('B1')

    def test_folder_packages_with_quoted_names(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / K.packet_file_name('abc:3#2')).write_text(json.dumps(B1))
            self.assertEqual(list(K.load_packages(d, 'B1')), ['abc:3#2'])


if __name__ == '__main__':
    unittest.main()
