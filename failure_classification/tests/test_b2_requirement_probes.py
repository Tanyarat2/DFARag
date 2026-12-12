"""The former requirement-probes entry point now uses evidence-only attribution."""
import unittest
from Question_generation.B2 import requirement_probes, evidence_only


class RequirementProbeEntryTests(unittest.TestCase):
    def test_public_entry_point_is_the_no_gold_engine(self):
        self.assertIs(requirement_probes.run_case, evidence_only.run_case)
        self.assertEqual(requirement_probes.PROTOCOL, 'requirement_probes_v6_upstream_matrix_no_gold')
        self.assertEqual(requirement_probes.ACCESS_POLICY, 'observed_records_only_v1')
