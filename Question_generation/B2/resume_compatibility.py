"""Allow only the audited V6 response-handling/scheduling patch to resume."""
import json

from .json_io import write_json as _write_json

LEGACY_V6_HASH = '2cfc5412d627c6056134b402da226bef52a3d811627e24b94c9f6c630fc00075'
PATCHED_V6_HASH = 'fce897492610723343e778819fba920ef32ce12950dcca9e1a65aae223244642'


def upgrade_transport_manifest(path, previous, current):
    """Inputs, prompts, models, policy and budget must remain byte-equivalent."""
    projected = {**previous, 'implementation_sha256': current['implementation_sha256']}
    if (previous.get('implementation_sha256') != LEGACY_V6_HASH
            or current['implementation_sha256'] != PATCHED_V6_HASH or projected != current):
        raise ValueError('Evidence/settings/protocol differ; use a NEW output directory')
    audit = path.with_name('resume_transport_patch.json')
    value = {'reason': 'Bounded malformed-response retries and restoration of unfinished planning attempts only.',
             'previous_manifest': previous, 'replacement_manifest': current,
             'prompts_or_model_settings_changed': False}
    if audit.exists() and json.loads(audit.read_text(encoding='utf-8')) != value:
        raise ValueError('A different checkpoint upgrade audit already exists')
    _write_json(audit, value)
    _write_json(path, current)
