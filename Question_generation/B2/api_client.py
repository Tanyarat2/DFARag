"""Resolve model credentials and destination before making any API request."""
import os
from urllib.parse import urlsplit


OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
OPENAI_BASE_URL = 'https://api.openai.com/v1'


def client_options():
    router_key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    key = router_key or os.environ.get('OPENAI_API_KEY', '').strip()
    if not key:
        raise ValueError('Set OPENROUTER_API_KEY or OPENAI_API_KEY in this terminal, or use --dry-run.')
    is_router = bool(router_key) or key.startswith('sk-or-')
    base_url = os.environ.get('OPENAI_BASE_URL', '').strip()
    if not base_url:
        base_url = OPENROUTER_BASE_URL if is_router else OPENAI_BASE_URL
    if is_router and urlsplit(base_url).hostname == 'api.openai.com':
        raise ValueError('An OpenRouter key is configured with the OpenAI endpoint. '
                         'In this PowerShell terminal run: '
                         '$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"')
    return {'api_key': key, 'base_url': base_url, 'max_retries': 2, 'timeout': 120}
