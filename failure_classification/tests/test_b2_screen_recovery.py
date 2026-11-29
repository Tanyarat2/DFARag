"""Screen formatting failures must not close available diagnostic investigations."""
import copy
import json
import tempfile
import unittest

from Question_generation.B2 import stage_adaptive as adaptive, evidence_guided as b2
from .test_b2_type_coverage import prepared_types, quotes
from .test_b2_stage_adaptive import Runner


def screen_fixture():
    case = prepared_types()
    payload = adaptive.stage_pack(case, 'Generation')
    payload['unavailable_checks'] = adaptive.unavailable_checks(case, 'Generation')
    checks = [{'code': c, 'status': 'unavailable' if c == 'E11' else 'not_applicable' if c in {'E15', 'E16'} else 'resolved',
        'basis': 'missing_records' if c == 'E11' else 'not_applicable' if c in {'E15', 'E16'} else 'comparison',
        'reason': 'Specific scoped comparison.', 'next_check': '',
        'evidence': [] if c == 'E11' else quotes(payload)} for c in payload['codes']]
    return payload, {'checks': checks}


class ScreenRecoveryTests(unittest.TestCase):
    def test_bad_quote_reopens_only_that_check_and_preserves_valid_siblings(self):
        payload, screen = screen_fixture()
        next(c for c in screen['checks'] if c['code'] == 'E10')['evidence'][0]['quote'] = 'NOT A SOURCE QUOTE'
        recovered, audit = adaptive.recover_screen([{'raw': json.dumps(screen)}], payload, {'abstained': False})
        states = {c['code']: c['status'] for c in recovered['checks']}
        self.assertEqual(states['E10'], 'needs_followup')
        self.assertEqual(states['E12'], 'resolved')
        self.assertEqual(states['E11'], 'unavailable')
        self.assertEqual(states['E16'], 'not_applicable')
        self.assertEqual(audit['E10']['origin'], 'administrative_unresolved_not_model_finding')
        adaptive.validate_screen(recovered, payload, {'abstained': False})

    def test_empty_or_duplicate_responses_cannot_declare_available_checks_unavailable(self):
        payload, screen = screen_fixture()
        screen['checks'].append(copy.deepcopy(screen['checks'][0]))
        recovered, _ = adaptive.recover_screen([{'raw': json.dumps(screen)}], payload, {'abstained': False})
        self.assertEqual(recovered['checks'][0]['status'], 'needs_followup')
        recovered, _ = adaptive.recover_screen([], payload, {'abstained': False})
        self.assertTrue(all(c['status'] == ('unavailable' if c['code'] == 'E11' else 'needs_followup')
                            for c in recovered['checks']))

    def test_not_applicable_is_valid_only_for_time_and_quantity_checks(self):
        payload, screen = screen_fixture()
        adaptive.validate_screen(screen, payload, {'abstained': False})
        screen['checks'][1].update(status='not_applicable', basis='not_applicable')
        with self.assertRaises(ValueError):
            adaptive.validate_screen(screen, payload, {'abstained': False})

    def test_actual_loop_asks_a_followup_instead_of_stopping_on_screen_error(self):
        class BrokenOnce(Runner):
            def call_json(self, role, prompt, payload, validator):
                value = super().call_json(role, prompt, payload, validator)
                if role == 'diagnostic_screen' and payload['stage'] == 'Generation' and self.screen_counts['Generation'] == 1:
                    next(c for c in value['checks'] if c['code'] == 'E10')['evidence'] = []
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': json.dumps(value), 'validation_error': 'Bad E10 citation'}])
                return value
        with tempfile.TemporaryDirectory() as temp:
            result = adaptive.run_case(prepared_types(), BrokenOnce(), temp)
        generation = [t for t in result['turns'] if t['stage'] == 'Generation']
        self.assertEqual(len(generation), 2)
        self.assertEqual(generation[1]['check_codes'], ['E10'])
        self.assertLessEqual(len(result['turns']), 6)

    def test_repeated_screen_failure_stops_at_budget_with_unresolved_reason(self):
        class AlwaysBroken(Runner):
            def call_json(self, role, prompt, payload, validator):
                if role == 'diagnostic_screen':
                    self.calls.append((role, copy.deepcopy(payload)))
                    raise b2.InvalidDiagnosticOutput(role, [{'raw': '{}', 'validation_error': 'Missing screen'}])
                return super().call_json(role, prompt, payload, validator)
        with tempfile.TemporaryDirectory() as temp:
            result = adaptive.run_case(prepared_types(), AlwaysBroken(), temp)
        self.assertEqual(len(result['turns']), 6)
        self.assertTrue(all(p['stop_reason'] == 'question_allocation_reached' for p in result['stage_progress'].values()))


if __name__ == '__main__':
    unittest.main()
