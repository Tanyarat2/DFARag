"""Validated run settings shared by YAML configuration and CLI overrides."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # project root
DEFAULT_CONFIG = PACKAGE_ROOT / 'conf/error_classification/config-classification.yaml'
PATH_FIELDS = {'input_file', 'output_dir', 'reuse_cache_from'}


@dataclass(frozen=True)
class ClassificationSettings:
    engine: str = 'legacy'
    model_name: str = 'gpt-4o-mini'
    max_failures: int = 16
    max_passes: int = 2
    method: str = 'b0'
    input_file: Path | None = None
    output_dir: Path | None = None
    limit: int | None = 10
    case_ids: list[str] | None = None
    workers: int = 4
    reuse_cache_from: Path | None = None
    api_base_url: str | None = None
    api_key_env: str = 'OPENAI_API_KEY'
    token_limit_parameter: str = 'max_completion_tokens'
    temperature_policy: str = 'send'
    verify_claims: bool = False
    official_ragchecker: bool = False
    generation_phase2: bool = False
    simple_e10_e13: bool = False
    preserve_trace_evidence: bool = False
    e5_e6_semantics: bool = False
    c11_retrieval: bool = False
    e10_conversion_guard: bool = False
    unanswerable_shortcut: bool = False
    compact_primary_prompt: bool = False
    compact_generation_prompt: bool = False
    chunking_anchor_rule: bool = False
    e7_document_rule: bool = False
    max_prompt_tokens: int | None = None
    context_window_tokens: int | None = None
    prompt_safety_margin_tokens: int = 1024

    def to_dict(self):
        return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}


def _path(value, base, key):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f'{key} must be a nonempty path or null')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_settings(config_path=DEFAULT_CONFIG, *, overrides=None):
    """YAML paths use its directory; explicit CLI paths use the working directory."""
    path = Path(config_path).expanduser().resolve()
    with path.open(encoding='utf-8') as source:
        document = yaml.safe_load(source)
    if not isinstance(document, dict) or set(document) != {'error_classification'}:
        raise ValueError('Config must contain one error_classification mapping')
    values = document['error_classification']
    if not isinstance(values, dict):
        raise ValueError('error_classification must be a mapping')
    values = dict(values)
    allowed = {field.name for field in fields(ClassificationSettings)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError('Unknown error_classification settings: ' + ', '.join(sorted(unknown)))
    for key in PATH_FIELDS & values.keys():
        values[key] = _path(values[key], path.parent, key)
    for key, value in (overrides or {}).items():
        if key not in allowed:
            raise ValueError(f'Unknown override: {key}')
        values[key] = _path(value, Path.cwd(), key) if key in PATH_FIELDS else value
    settings = ClassificationSettings(**values)
    from ..api.prompt_budget import PromptBudget
    PromptBudget(settings.max_prompt_tokens, settings.context_window_tokens, settings.prompt_safety_margin_tokens)
    if settings.engine not in ('legacy', 'staged'):
        raise ValueError('engine must be legacy or staged')
    if type(settings.e5_e6_semantics) is not bool or (settings.e5_e6_semantics and settings.engine != 'staged'):
        raise ValueError('e5_e6_semantics must be boolean and requires engine=staged')
    if type(settings.c11_retrieval) is not bool or (settings.c11_retrieval and settings.engine != 'staged'):
        raise ValueError('c11_retrieval must be boolean and requires engine=staged')
    if settings.c11_retrieval and settings.e5_e6_semantics:
        raise ValueError('Choose one retrieval experiment')
    if type(settings.e10_conversion_guard) is not bool or (settings.e10_conversion_guard and settings.engine != 'staged'):
        raise ValueError('e10_conversion_guard must be boolean and requires engine=staged')
    if settings.e10_conversion_guard and settings.simple_e10_e13:
        raise ValueError('Evaluate e10_conversion_guard separately from simple_e10_e13')
    if type(settings.unanswerable_shortcut) is not bool or (settings.unanswerable_shortcut and settings.engine != 'staged'):
        raise ValueError('unanswerable_shortcut must be boolean and requires engine=staged')
    for name in ('compact_primary_prompt', 'compact_generation_prompt', 'chunking_anchor_rule', 'e7_document_rule'):
        if type(getattr(settings, name)) is not bool or (getattr(settings, name) and settings.engine != 'staged'):
            raise ValueError(name + ' must be boolean and requires engine=staged')
    if type(settings.generation_phase2) is not bool or (settings.generation_phase2 and settings.engine != 'staged'):
        raise ValueError('generation_phase2 must be boolean and requires engine=staged when enabled')
    if type(settings.preserve_trace_evidence) is not bool or (settings.preserve_trace_evidence and settings.engine != 'staged'):
        raise ValueError('preserve_trace_evidence must be boolean and requires engine=staged')
    if type(settings.simple_e10_e13) is not bool or (settings.simple_e10_e13 and settings.engine != 'staged'):
        raise ValueError('simple_e10_e13 must be boolean and requires engine=staged')
    if settings.simple_e10_e13 and settings.verify_claims:
        raise ValueError('simple_e10_e13 must not add duplicate verify_claims')
    if type(settings.verify_claims) is not bool:
        raise ValueError('verify_claims must be boolean')
    if settings.verify_claims and settings.engine != 'staged':
        raise ValueError('verify_claims requires engine=staged')
    if type(settings.official_ragchecker) is not bool:
        raise ValueError('official_ragchecker must be boolean')
    if settings.official_ragchecker and settings.engine != 'staged':
        raise ValueError('official_ragchecker requires engine=staged')
    if settings.official_ragchecker and settings.verify_claims:
        raise ValueError('Choose official_ragchecker or custom verify_claims, not both')
    if not isinstance(settings.model_name, str) or not settings.model_name.strip():
        raise ValueError('model_name must be a nonempty string')
    for key, low, high in [('max_failures', 1, 16), ('max_passes', 1, 2), ('workers', 1, None), ('limit', 1, None)]:
        value = getattr(settings, key)
        if key == 'limit' and value is None:
            continue
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f'{key} must be an integer from {low}' + (f' to {high}' if high is not None else ' or greater'))
    if settings.method not in ('b0', 'b1', 'b2'):
        raise ValueError('method must be b0, b1 or b2')
    if settings.input_file is None or settings.output_dir is None:
        raise ValueError('input_file and output_dir are required')
    if settings.case_ids is not None:
        if not isinstance(settings.case_ids, list) or not all(isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip() for v in settings.case_ids):
            raise ValueError('case_ids must be a list of nonempty IDs or null')
        settings = ClassificationSettings(**dict(asdict(settings), case_ids=[str(v) for v in settings.case_ids]))
    # Validate connection options without creating a client or making a request.
    import re
    if not isinstance(settings.api_key_env, str) or not re.fullmatch(r'[A-Za-z_]\w*', settings.api_key_env):
        raise ValueError('api_key_env must name an environment variable, not contain a credential')
    if settings.token_limit_parameter not in ('max_completion_tokens', 'max_tokens'):
        raise ValueError('token_limit_parameter must be max_completion_tokens or max_tokens')
    if settings.temperature_policy not in ('send','omit'):
        raise ValueError('temperature_policy must be send or omit')
    if settings.api_base_url is not None:
        from error_classification.evidence_staged_method.api.client import ClassifierRunner
        if not isinstance(settings.api_base_url, str):
            raise ValueError('api_base_url must be a URL string or null')
        ClassifierRunner.validate_api_base_url(settings.api_base_url)
    return settings
