"""OpenRouter keys must not be sent to OpenAI by an implicit SDK default."""
import unittest
from unittest.mock import patch

from Question_generation.B2.api_client import client_options, OPENROUTER_BASE_URL, OPENAI_BASE_URL


class B2APIRoutingTests(unittest.TestCase):
    def test_openrouter_key_in_existing_variable_selects_openrouter(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'sk-or-test-fixture'}, clear=True):
            self.assertEqual(client_options()['base_url'], OPENROUTER_BASE_URL)

    def test_dedicated_openrouter_key_is_supported_and_takes_precedence(self):
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'router-test-fixture',
                                      'OPENAI_API_KEY': 'other-test-fixture'}, clear=True):
            options = client_options()
        self.assertEqual(options['base_url'], OPENROUTER_BASE_URL)
        self.assertEqual(options['api_key'], 'router-test-fixture')

    def test_explicit_wrong_endpoint_fails_without_disclosing_key(self):
        key = 'sk-or-private-test-fixture'
        with patch.dict('os.environ', {'OPENAI_API_KEY': key, 'OPENAI_BASE_URL': OPENAI_BASE_URL}, clear=True):
            with self.assertRaisesRegex(ValueError, 'OPENAI_BASE_URL') as error:
                client_options()
        self.assertNotIn(key, str(error.exception))

    def test_explicit_gateway_is_respected(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'sk-or-test-fixture',
                                      'OPENAI_BASE_URL': 'https://gateway.example/v1'}, clear=True):
            self.assertEqual(client_options()['base_url'], 'https://gateway.example/v1')

    def test_non_router_key_keeps_openai_default(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'openai-test-fixture'}, clear=True):
            self.assertEqual(client_options()['base_url'], OPENAI_BASE_URL)

    def test_missing_key_has_actionable_message(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'OPENROUTER_API_KEY'):
                client_options()


if __name__ == '__main__':
    unittest.main()
