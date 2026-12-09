import unittest

from Question_generation.B2.diagnostic_verification import restore_quote_whitespace, validate_verification


class QuoteWhitespaceTests(unittest.TestCase):
    def sample(self, text, quote):
        payload = {'retrieved_candidates': [], 'generation_context': [
            {'chunk_id': 'p', 'text': text}]}
        value = {'claims': [{'claim': 'Trading is available.', 'status': 'supported',
                            'evidence': [{'chunk_id': 'p', 'quote': quote}],
                            'explanation': 'The passage states the hours.'}], 'unresolved': []}
        return value, payload

    def test_restores_unique_original_span_and_preserves_input(self):
        value, payload = self.sample('allows traders to   trade online 24 hours a day.',
                                     'to trade online 24 hours a day.')
        fixed, repairs = restore_quote_whitespace(value, payload)
        validate_verification(fixed, payload)
        self.assertEqual(fixed['claims'][0]['evidence'][0]['quote'],
                         'to   trade online 24 hours a day.')
        self.assertEqual(len(repairs), 1)
        self.assertEqual(value['claims'][0]['evidence'][0]['quote'],
                         'to trade online 24 hours a day.')

    def test_rejects_changed_words_punctuation_and_ambiguous_spans(self):
        for text, quote in [
            ('trade online 24 hours a day.', 'trade online 20 hours a day.'),
            ('trade online 24 hours a day', 'trade online 24 hours a day.'),
            ('trade  online; trade   online', 'trade online'),
        ]:
            with self.subTest(text=text):
                value, payload = self.sample(text, quote)
                fixed, repairs = restore_quote_whitespace(value, payload)
                self.assertFalse(repairs)
                with self.assertRaises(ValueError):
                    validate_verification(fixed, payload)
