"""mt_v1 extended E12: offline, synthetic data only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from error_classification.evidence_staged_method.taxonomy import labels
from error_classification.evidence_staged_method.pipeline import staged
from error_classification.evidence_staged_method.evidence import multiturn_reliability as reliability
from error_classification.evidence_staged_method.evidence import multiturn_generation
from error_classification.evidence_staged_method.evidence import generation_claims
from error_classification.ESEC.multi_turn import generation as e12
from error_classification.ESEC.multi_turn import run as run_mt_v1

e12.install_e12()

ANSWER = 'I am sorry, the provided documents do not say how long the warranty lasts.'
SUPPORTED = [{'relation': 'supported', 'fact_ids': ['F1'], 'validation_errors': [],
              'question_relation': 'answers_request'}]


def case(answerability='ANSWERABLE'):
    return {'original_question': 'How long does the synthetic warranty last?',
            'original_rag_answer': ANSWER, 'conversation_history': [],
            'pipeline_metadata': {'recorded_answerability': answerability}}


def item(**extra):
    value = {'fact_id': 'F1', 'reason': 'The warranty length is in the supplied passage.',
             'essentiality': 'explicit_request', 'essential_reason': 'It is the asked value.',
             'request_quote': 'How long does the synthetic warranty last?', 'request_message_index': None}
    value.update(extra)
    return value


QUOTE = 'the provided documents do not say'
ABSTAINED = {'F1': {'fact_id': 'F1', 'response_behavior': 'abstained', 'acknowledged_limitation': True,
                    'limitation_quote': QUOTE}}


def check(item_value, case_value, assessments=(), behaviors=ABSTAINED):
    token = e12._BEHAVIORS.set(behaviors)
    try:
        return reliability.omission_errors(item_value, case_value, list(assessments))
    finally:
        e12._BEHAVIORS.reset(token)


def e12_text(categories):
    return next(c.description for c in categories if c.code == 'E12')


class ExtendedE12Tests(unittest.TestCase):
    def test_definition_replaced_everywhere_others_unchanged(self):
        for module in (labels, staged, multiturn_generation):
            self.assertIn('unnecessary abstention', e12_text(module.FAILURE_CATEGORIES))
        old = {c.code: c.description for c in e12._FROZEN_E12['FAILURE_CATEGORIES']}
        for c in labels.FAILURE_CATEGORIES:
            if c.code in ('E5', 'E6'):   # may be swapped by retrieval_mt when another test ran install()
                from error_classification.ESEC.multi_turn import retrieval as retrieval_mt
                self.assertIn(c.description, (old[c.code], retrieval_mt.E5_MT, retrieval_mt.E6_MT))
            elif c.code == 'E8':      # may be swapped by e8_prof when another test ran install()
                from error_classification.ESEC.multi_turn import reranking as e8_prof
                self.assertIn(c.description, (old[c.code], e8_prof.E8_MT))
            elif c.code != 'E12':
                self.assertEqual(c.description, old[c.code])
        self.assertNotIn('unnecessary abstention', old['E12'])

    def test_prompts_updated(self):
        self.assertNotIn(e12.OLD_INSTRUCTION, multiturn_generation.INSTRUCTIONS)
        self.assertIn('unnecessary_abstention', multiturn_generation.INSTRUCTIONS)
        self.assertIn('unnecessary_abstention', reliability.OMISSION_INSTRUCTIONS)

    def test_contract_adds_fields(self):
        shape = {'type': 'object', 'properties': {'fact_id': {'type': 'string'}, 'reason': {'type': 'string'}}}
        multiturn_generation.add_omission_contract(shape)
        self.assertIn('omission_kind', shape['required'])
        self.assertIn('abstention_quote', shape['required'])
        self.assertIn('essentiality', shape['required'])

    def test_abstention_allowed_without_correct_part(self):
        self.assertEqual(check(item(omission_kind='unnecessary_abstention', abstention_quote=QUOTE), case()), [])

    def test_partial_omission_still_needs_correct_part(self):
        errors = check(item(omission_kind='partial_omission', abstention_quote=None), case())
        self.assertIn(e12.CORRECT_PART_ERROR, errors)
        self.assertEqual(check(item(omission_kind='partial_omission', abstention_quote=None), case(), SUPPORTED), [])

    def test_abstention_needs_exact_quote(self):
        for quote in (None, 'short', 'text that is not in the answer'):
            errors = check(item(omission_kind='unnecessary_abstention', abstention_quote=quote), case())
            self.assertTrue(any('exact abstention quote' in e for e in errors), quote)

    def test_not_on_unanswerable_turn(self):
        errors = check(item(omission_kind='unnecessary_abstention', abstention_quote=QUOTE), case('UNANSWERABLE'))
        self.assertTrue(any('unanswerable' in e for e in errors))

    def test_frozen_anchor_and_essentiality_checks_kept(self):
        errors = check(item(omission_kind='unnecessary_abstention', abstention_quote=QUOTE,
            essentiality='optional_background', request_quote='not in the question'), case())
        self.assertTrue(any('essential requested aspect' in e for e in errors))
        self.assertTrue(any('exact user-request anchor' in e for e in errors))

    def test_non_refusal_text_is_not_an_abstention(self):
        # Codex repro: an answer that does not decline, quoted as if it were a refusal.
        greeting = dict(case(), original_rag_answer='Welcome to our store.')
        answered = {'F1': {'fact_id': 'F1', 'response_behavior': 'answered', 'acknowledged_limitation': False,
                           'limitation_quote': None}}
        errors = check(item(omission_kind='unnecessary_abstention', abstention_quote='Welcome to our store.'),
                       greeting, behaviors=answered)
        self.assertTrue(any('response_behavior=abstained' in e for e in errors))
        self.assertTrue(any('limitation_quote' in e for e in errors))

    def test_abstention_quote_must_match_limitation_quote(self):
        other = dict(case(), original_rag_answer=ANSWER + ' Please contact the shop for more help.')
        errors = check(item(omission_kind='unnecessary_abstention',
                            abstention_quote='Please contact the shop for more help.'), other)
        self.assertTrue(any('must match the limitation_quote' in e for e in errors))

    def test_no_behavior_record_rejects_abstention(self):
        errors = check(item(omission_kind='unnecessary_abstention', abstention_quote=QUOTE), case(), behaviors=None)
        self.assertTrue(any('same coverage record' in e for e in errors))

    def test_wrapper_passes_behaviors_from_same_record(self):
        self.assertIs(generation_claims.findings_from_claims, e12.findings_from_claims)
        self.assertIs(staged.findings_from_claims, e12.findings_from_claims)
        self.assertIs(multiturn_generation.findings_from_claims, e12.findings_from_claims)
        seen = {}
        def frozen(raw, *args, **kwargs):
            seen['errors'] = reliability.omission_errors(raw['omissions'][0], args[0], [])
            return 'ok'
        raw = {'requirements': list(ABSTAINED.values()),
               'omissions': [item(omission_kind='unnecessary_abstention', abstention_quote=QUOTE)]}
        with patch.dict(e12._FROZEN_E12, findings_from_claims=frozen):
            self.assertEqual(e12.findings_from_claims(raw, case(), [], {}), 'ok')
        self.assertEqual(seen['errors'], [])
        self.assertIsNone(e12._BEHAVIORS.get())


class ManifestTests(unittest.TestCase):
    def test_existing_output_manifest_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'old_run'
            out.mkdir()
            (out / 'mesec_manifest.json').write_text('{"old": true}')
            def refuse(argv):
                raise SystemExit('Use a new output directory')
            with patch.object(run_mt_v1, 'install', lambda config: None), \
                    patch.object(run_mt_v1.run_multiturn, 'main', refuse), self.assertRaises(SystemExit):
                run_mt_v1.main(['--output', str(out)])
            self.assertEqual(json.loads((out / 'mesec_manifest.json').read_text()), {'old': True})

    def test_new_output_gets_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'new_run'
            with patch.object(run_mt_v1, 'install', lambda config: None), \
                    patch.object(run_mt_v1.run_multiturn, 'main', lambda argv: out.mkdir()):
                run_mt_v1.main(['--output', str(out)])
            self.assertEqual(json.loads((out / 'mesec_manifest.json').read_text())['e12_policy'], e12.E12_POLICY)


if __name__ == '__main__':
    unittest.main()
