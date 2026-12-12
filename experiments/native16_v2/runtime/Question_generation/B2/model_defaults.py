"""Budget model defaults for the project's OpenRouter workflow."""

DEFAULT_MODEL = 'openai/gpt-6-luna'
REASONING_EFFORTS = ('none', 'low', 'medium', 'high', 'xhigh', 'max')


def reasoning_effort_for(model, requested=None):
    if requested is not None:
        if requested not in REASONING_EFFORTS:
            raise ValueError('Unsupported reasoning effort: ' + str(requested))
        return requested
    if model in {'openai/gpt-6-luna', 'gpt-6-luna'}:
        return 'low'
    # Preserve provider defaults for other models unless explicitly requested.
    return None
