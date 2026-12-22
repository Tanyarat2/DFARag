"""Offline, conservative request sizing; never shorten classification evidence.

UTF-8 bytes conservatively estimate text tokens without assuming the routed
model's tokenizer or downloading vocabulary files. This is not exact provider
token accounting or a guarantee about provider-specific message/schema overhead.
"""
from dataclasses import asdict, dataclass
import json


class PromptBudgetExceeded(ValueError):
    """A fresh request was blocked locally before calling the model API."""
    def __init__(self, report):
        self.report = report
        super().__init__(
            f"Prompt budget exceeded at {report['stage']}: "
            f"estimated input={report['estimated_input_tokens']}, "
            f"reserved output={report['reserved_output_tokens']}, "
            f"safety margin={report['safety_margin_tokens']}; "
            + '; '.join(report['violations'])
            + '. No model request sent; no history or evidence removed.')


@dataclass(frozen=True)
class PromptBudget:
    max_prompt_tokens: int | None = None
    context_window_tokens: int | None = None
    safety_margin_tokens: int = 1024

    def __post_init__(self):
        for name in ('max_prompt_tokens', 'context_window_tokens'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f'{name} must be a positive integer or null')
        if type(self.safety_margin_tokens) is not int or self.safety_margin_tokens < 0:
            raise ValueError('safety_margin_tokens must be a nonnegative integer')

    def to_dict(self):
        return dict(asdict(self), estimator='utf8_bytes_conservative', exact_token_count=False,
            unknown_limit_policy='Measure and report; enforce only explicitly configured limits',
            truncation=False)

    def inspect(self, stage, arguments):
        """Count actual messages and response-format/schema sent by the client."""
        payload = {'messages': arguments['messages']}
        if arguments.get('response_format') is not None:
            payload['response_format'] = arguments['response_format']
        serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        estimated_input = len(serialized.encode('utf-8'))
        output = arguments.get('max_completion_tokens', arguments.get('max_tokens'))
        if type(output) is not int or output <= 0:
            raise ValueError('A positive output-token reservation is required for prompt sizing')
        total = estimated_input + output + self.safety_margin_tokens
        violations = []
        if self.max_prompt_tokens is not None and estimated_input > self.max_prompt_tokens:
            violations.append(f'input estimate exceeds configured {self.max_prompt_tokens} tokens')
        if self.context_window_tokens is not None and total > self.context_window_tokens:
            violations.append(f'input + output + margin exceeds configured context {self.context_window_tokens} tokens')
        return dict(stage=stage, model=arguments.get('model'), status='over_limit' if violations else (
            'within_configured_limits' if self.max_prompt_tokens is not None or self.context_window_tokens is not None
            else 'limit_not_configured'), input_characters=len(serialized), input_utf8_bytes=estimated_input,
            estimated_input_tokens=estimated_input, reserved_output_tokens=output,
            safety_margin_tokens=self.safety_margin_tokens, estimated_total_tokens=total,
            max_prompt_tokens=self.max_prompt_tokens, context_window_tokens=self.context_window_tokens,
            estimator='utf8_bytes_conservative', exact_token_count=False,
            schema_included='response_format' in payload, violations=violations,
            evidence_truncated=False, model_request_sent=False)
