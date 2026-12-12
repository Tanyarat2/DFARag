"""Original Vector query encoding policy through an explicitly recorded OpenRouter route.

API contract: https://openrouter.ai/docs/api/api-reference/embeddings/create-embeddings
The existing index identity stays unchanged; query caches record the new transport.
"""
import hashlib
import json
from pathlib import Path

from .api_client import client_options
from .dynamic_followup_q import _write_json


MODEL = 'openai/text-embedding-3-small'
ENDPOINT = 'https://openrouter.ai/api/v1'


class OpenRouterQueryEncoder:
    def __init__(self, cache_path, client=None):
        import tiktoken
        from srcs.rag.openai_vector import embedding_identity
        self.cache_path = Path(cache_path).with_suffix('.openrouter.json')
        self.identity = {**embedding_identity(), 'provider': 'openrouter',
                         'endpoint': ENDPOINT, 'embedding_model': MODEL}
        self.tokenizer = tiktoken.get_encoding('cl100k_base')
        self.client = client
        self.stats = {'api_requests': 0, 'api_input_tokens': 0, 'cache_hits': 0}

    def encode(self, texts, *, batch_size=128, **kwargs):
        import numpy as np
        from srcs.rag.openai_vector import MAX_INPUT_TOKENS, normalized, wire_text
        cache = (json.loads(self.cache_path.read_text(encoding='utf-8'))
                 if self.cache_path.exists() else {'identity': self.identity, 'windows': {}, 'requests': []})
        if cache['identity'] != self.identity:
            raise ValueError('OpenRouter query cache identity differs')
        if not texts:
            return np.empty((0, 1536), dtype=np.float32)
        groups, pending = [], {}
        for text in texts:
            tokens = self.tokenizer.encode(wire_text(text), disallowed_special=())
            if not tokens:
                raise ValueError('Cannot embed an empty query')
            group = []
            for start in range(0, len(tokens), MAX_INPUT_TOKENS):
                window = tokens[start:start + MAX_INPUT_TOKENS]
                key = hashlib.sha256(json.dumps([self.identity, window], sort_keys=True).encode()).hexdigest()
                group.append((key, len(window)))
                if key not in cache['windows']:
                    pending[key] = window
                else:
                    self.stats['cache_hits'] += 1
            groups.append(group)
        if pending and self.client is None:
            from openai import OpenAI
            options = client_options()
            if options['base_url'].rstrip('/') != ENDPOINT:
                raise ValueError('Vector query embeddings require the configured OpenRouter endpoint')
            self.client = OpenAI(**options)
        keys = list(pending)
        # A query normally has one window; keep larger batches below native token limits.
        width = max(1, min(batch_size, 16))
        for start in range(0, len(keys), width):
            batch = keys[start:start + width]
            response = self.client.embeddings.create(
                model=MODEL, input=[pending[k] for k in batch], dimensions=1536,
                encoding_format='float')
            if response.model not in (MODEL, 'text-embedding-3-small'):
                raise ValueError('OpenRouter returned a different embedding model')
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError('OpenRouter returned missing or duplicate embedding indices')
            vectors = [normalized(item.embedding).tolist() for item in items]
            cache['windows'].update(zip(batch, vectors))
            usage = response.usage.model_dump() if response.usage else None
            cache['requests'].append({'model': response.model, 'endpoint': ENDPOINT, 'usage': usage})
            _write_json(self.cache_path, cache)
            self.stats['api_requests'] += 1
            self.stats['api_input_tokens'] += getattr(response.usage, 'prompt_tokens', 0)
        return np.stack([normalized(sum(
            normalized(cache['windows'][key]) * length for key, length in group
        ) / sum(length for _, length in group)) for group in groups])

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
