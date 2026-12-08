"""MTRAG-only request budgets, durable checkpoints and exact cache recovery."""
import copy
import hashlib
import json
from pathlib import Path

from .client import ClassifierRunner, _hash_json


class ConfigurationError(RuntimeError):
    """Stop the pilot rather than continuing with invalid API settings."""


def load_recovery_cache(directory, cases):
    """Read caches only after verifying unchanged recorded execution inputs.

    No historical result is rewritten. Each cached response still has to match
    its exact request hash and pass the current evidence validator at use time.
    """
    directory = Path(directory)
    if not (directory / 'classifier_inputs.json').exists() and (directory / 'run').is_dir():
        directory = directory / 'run'
    previous = json.loads((directory / 'classifier_inputs.json').read_text(encoding='utf-8'))
    if not isinstance(previous, list) or any(not isinstance(c, dict) or not c.get('case_id') for c in previous):
        raise ValueError('Recovery inputs must be a list of prepared cases')
    by_id = {c['case_id']: c for c in previous}
    if len(by_id) != len(previous):
        raise ValueError('Duplicate case IDs in recovery inputs')
    fields = ('case_id', 'turn_id', 'original_question', 'original_rag_answer', 'gold_answer',
              'conversation_history', 'generation_history', 'retrieved_candidates', 'generation_context',
              'source_documents', 'indexed_chunks', 'trace_status', 'history_evidence', 'historical_evidence',
              'rewritten_question')
    caches = {}
    for case in cases:
        qid = case['case_id']
        old = by_id.get(qid)
        if old is None or any(old.get(key) != case.get(key) for key in fields):
            raise ValueError(f'Recovery requires unchanged target/execution inputs: {qid}')
        # New evaluator references/exposure annotations cannot reuse older
        # per-claim checkpoints. Legacy inputs without this optional packet
        # remain readable when both sides omit it.
        if old.get('conversation_context') != case.get('conversation_context'):
            raise ValueError(f'Recovery requires unchanged conversation context: {qid}')
        identity = ('conversation_id', 'target_turn', 'dataset_turn', 'task_id', 'method', 'run', 'history_evidence_policy',
                    'history_input_policy', 'rewritten_question_source', 'corpus_domain', 'recorded_answerability', 'answerability_provenance')
        if any(old.get('pipeline_metadata', {}).get(k) != case['pipeline_metadata'].get(k) for k in identity):
            raise ValueError(f'Recovery target identity differs: {qid}')
        basename = hashlib.sha256(qid.encode('utf-8')).hexdigest() + '.json'
        path = directory / 'case_caches' / basename
        cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if not isinstance(cache, dict):
            raise ValueError(f'Invalid recovery cache: {qid}')
        caches[qid] = {key: copy.deepcopy(value) for key, value in cache.items()
                       if isinstance(key, str) and isinstance(value, dict) and
                       (value.get('parsed') is not None or
                        value.get('kind') == 'mtrag_validated_claim_v2' and isinstance(value.get('judgment'), dict))}
    return caches


class MultiturnRunner(ClassifierRunner):
    """Leave the single-turn client and its request identities unchanged."""
    def __init__(self, *args, checkpoint_path=None, generation_max_output_tokens=6000,
                 coverage_max_output_tokens=4000, generation_reasoning_effort=None, spending_guard=None, **kwargs):
        for budget in (generation_max_output_tokens, coverage_max_output_tokens):
            if type(budget) is not int or budget < 256:
                raise ValueError('Generation output budgets must be integers of at least 256 tokens')
        if generation_reasoning_effort not in (None, 'none', 'low', 'medium', 'high'):
            raise ValueError('Unsupported explicit generation reasoning effort')
        self.generation_max_output_tokens = generation_max_output_tokens
        self.coverage_max_output_tokens = coverage_max_output_tokens
        self.generation_reasoning_effort = generation_reasoning_effort
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._active_policy = None
        self._response_metadata = None
        self.response_metadata = []
        self.document_prompt_checks = []
        self.claim_checkpoint_hits = 0
        self.spending_guard = spending_guard
        super().__init__(*args, **kwargs)

    def request_hash(self, **kwargs):
        base = super().request_hash(**kwargs)
        policy = self.generation_policy(kwargs['stage'])
        if getattr(self, 'history_evidence_fingerprint', None) is None:
            return _hash_json({'base_request': base, 'mtrag_output_policy': policy}) if policy else base
        from ..evidence.history_evidence import POLICY
        from ..evidence.multiturn_reliability import POLICY as RELIABILITY_POLICY
        return _hash_json({'base_request': base, 'mtrag_output_policy': policy,
            'history_policy': POLICY, 'reliability_policy': RELIABILITY_POLICY,
            'history_evidence': getattr(self, 'history_evidence_fingerprint', None)})

    def generation_policy(self, stage):
        if not stage.startswith('staged_generation_'):
            return None
        cap = self.coverage_max_output_tokens if stage.startswith('staged_generation_coverage_') else self.generation_max_output_tokens
        return {'policy': 'mtrag_generation_output_v1', 'max_output_tokens': cap,
                'reasoning_effort': self.generation_reasoning_effort}

    def build_chat_completion_arguments(self, *args, **kwargs):
        if getattr(self, 'spending_guard', None) is not None:
            self.spending_guard.before_request()
        result = super().build_chat_completion_arguments(*args, **kwargs)
        if self._active_policy and self.generation_reasoning_effort is not None:
            result['reasoning_effort'] = self.generation_reasoning_effort
        return result

    def record_chat_completion_usage(self, response):
        usage = super().record_chat_completion_usage(response)
        raw_usage = response.usage
        self._response_metadata = {
            'response_id': getattr(response, 'id', None),
            'served_model': getattr(response, 'model', None),
            'provider': getattr(response, 'provider', None),
            'finish_reason': response.choices[0].finish_reason,
            'reported_usage': raw_usage.model_dump() if hasattr(raw_usage, 'model_dump') else usage,
        }
        if getattr(self, 'spending_guard', None) is not None:
            self.spending_guard.observe(getattr(response, 'id', None), self._response_metadata['reported_usage'])
        return usage

    def ask_json(self, **kwargs):
        stage = kwargs['stage']
        if getattr(self, 'history_evidence_fingerprint', None) is not None:
            from ..evidence.document_text_pool import compact_document_prompt
            kwargs['prompt'], sizing = compact_document_prompt(kwargs['prompt'])
            self.document_prompt_checks.append(dict(sizing, stage=stage))
        self._active_policy = self.generation_policy(stage)
        self._response_metadata = None
        if self._active_policy:
            kwargs['max_completion_tokens'] = self._active_policy['max_output_tokens']
        try:
            result = super().ask_json(**kwargs)
            if (getattr(self, 'spending_guard', None) is not None and not result.get('cache_hit')
                    and self._response_metadata is None and result.get('error_type') not in (None, 'SpendingError')):
                self.spending_guard.unknown_cost_responses += 1
            entry = {'stage': stage, 'output_policy': copy.deepcopy(self._active_policy),
                     'response_metadata': copy.deepcopy(self._response_metadata), **result}
            self.response_metadata.append({key: copy.deepcopy(entry.get(key)) for key in
                ('stage', 'request_hash', 'cache_hit', 'usage', 'error_type', 'http_status', 'response_metadata', 'output_policy')})
            if self.checkpoint_path is not None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with self.checkpoint_path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    stream.flush()
            if result.get('error_type') == 'SpendingError':
                from .spending import SpendingError
                raise SpendingError(result.get('error', 'Pilot spending check stopped further requests'))
            if result.get('http_status') in (400, 401, 402, 403, 404, 422):
                raise ConfigurationError(result.get('error', 'API configuration rejected'))
            return result
        finally:
            self._active_policy = None
