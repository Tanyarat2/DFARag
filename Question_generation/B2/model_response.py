"""Validate completion envelopes without logging prompts or raw provider bodies."""
import re


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


class InvalidModelResponse(RuntimeError):
    """A successful HTTP request did not contain usable completion text."""
    def __init__(self, role, model, reason, *, retryable=True, provider_code=None):
        self.retryable = retryable
        self.provider_code = provider_code
        detail = f' (provider code {provider_code})' if provider_code is not None else ''
        super().__init__(f'Model response for {role} ({model}): {reason}{detail}. '
                         'Completed checkpoints and successful cached requests are retained.')


def completion_text(response, *, role, model):
    """OpenAI-compatible gateways can return an error envelope with HTTP 200."""
    extra = field(response, 'model_extra') or {}
    error = field(response, 'error') or field(extra, 'error')
    if error:
        code = field(error, 'code', field(error, 'status'))
        # Never echo provider messages: they may contain request text or credentials.
        code = str(code) if isinstance(code, (str, int)) and not isinstance(code, bool) else None
        if code is not None and not re.fullmatch(r'[\w.-]{1,80}', code):
            code = None
        fatal = {'400', '401', '402', '403', '404', '422', 'insufficient_quota',
                 'invalid_api_key', 'invalid_request_error', 'authentication_error',
                 'permission_denied', 'model_not_found', 'context_length_exceeded'}
        raise InvalidModelResponse(role, model, 'provider returned an error envelope',
                                   retryable=code not in fatal, provider_code=code)
    choices = field(response, 'choices')
    if not isinstance(choices, (list, tuple)) or not choices:
        raise InvalidModelResponse(role, model, 'missing or empty completion choices')
    choice = choices[0]
    message = field(choice, 'message')
    if field(message, 'refusal') or field(choice, 'finish_reason') == 'content_filter':
        raise InvalidModelResponse(role, model, 'completion was refused or filtered', retryable=False)
    content = field(message, 'content')
    if not isinstance(content, str) or not content.strip():
        if field(choice, 'finish_reason') == 'length':
            raise InvalidModelResponse(role, model, 'token limit reached without final text', retryable=False)
        raise InvalidModelResponse(role, model, 'missing or empty message text')
    return content
