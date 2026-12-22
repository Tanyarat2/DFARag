"""Translate the project QG YAML run settings to validated runner arguments.

Only run settings belong here. The evaluated method remains in config.py and the
selected profile. YAML paths are project-relative; explicit CLI paths keep their
usual meaning. Loading a config never authorizes paid execution.
"""
from pathlib import Path

RUN_KEYS = frozenset(('rag', 'profile', 'data', 'mode', 'backend', 'select',
                      'candidate_mode', 'cases', 'limit', 'output', 'budget_usd',
                      'max_questions', 'replay'))


def arguments(path, root):
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str) or key in result:
                raise ValueError('config keys must be unique strings')
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    config = yaml.load(Path(path).read_text(encoding='utf-8'), Loader=UniqueLoader)
    if not isinstance(config, dict) or set(config) != {'version', 'run'}:
        raise ValueError('config must contain only version and run')
    if type(config['version']) is not int or config['version'] != 1:
        raise ValueError('unsupported question-generation config version; expected 1')
    run = config['run']
    if not isinstance(run, dict) or set(run) - RUN_KEYS:
        raise ValueError('run must contain supported runner settings only')
    if run.get('mode', 'dry-run') != 'dry-run':
        raise ValueError('config cannot enable paid execution; use --mode execute explicitly with the existing approval')

    def project_path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('config paths must be nonempty strings')
        p = Path(value)
        return str(p if p.is_absolute() else root / p)

    result = []
    for key, value in run.items():
        if value is None:
            continue
        if key == 'replay':
            if not isinstance(value, list) or not value:
                raise ValueError('replay must be a nonempty list of saved run paths')
            result += ['--replay', *map(project_path, value)]
            continue
        if key == 'cases':
            if isinstance(value, list):
                if not value or any(not isinstance(v, str) or not v.strip() or ',' in v for v in value):
                    raise ValueError('cases must be a nonempty list of case IDs')
                value = ','.join(value)
            elif not isinstance(value, str) or not value.strip():
                raise ValueError('cases must be a list of case IDs or a comma-separated string')
        elif key in ('data', 'output'):
            value = project_path(value)
        elif isinstance(value, (list, dict, bool)):
            raise ValueError(f'{key} must be a scalar runner setting')
        result += ['--' + key.replace('_', '-'), str(value)]
    return result
