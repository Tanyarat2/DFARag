"""ours_v2 record used by U1 (question_generation/.../run_small3.py and pair_probe/run_u1_classify.py).

Reads error_classification/conf/ESEC_frozen_versions.json (moved from conf/runs/ours_singleturn_frozen_versions.json):
  version_options(...)  the ESEC options a version runs with (ours_v2: all five on).
  changed_files(name)   ENGINE files (error_classification/evidence_staged_method/) whose hash differs from that
                        version; empty list = engine unchanged. Since 2026-12-08 only the engine is checked (the old
                        runner comparisons/run_comparison.py and its settings were moved to the trash).
Trimmed from the old comparisons/ours_vs_dragon_dragonball_20261127/frozen.py (in the trash).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSIONS = ROOT / 'error_classification/conf/ESEC_frozen_versions.json'
ENGINE = 'error_classification/evidence_staged_method'
SKIP_DIRS = {'tests', 'pilots', '__pycache__'}


def load_versions():
    return json.loads(VERSIONS.read_text()) if VERSIONS.exists() else {}


def version_options(version):
    if 'options' in version:
        return dict(version['options'])
    flags = set(version.get('run_flags') or [])
    return dict(max_passes=2, max_failures=16, unanswerable_shortcut='--unanswerable-shortcut' in flags,
                compact_primary_prompt='--compact-prompts' in flags, compact_generation_prompt='--compact-prompts' in flags,
                chunking_anchor_rule='--chunking-anchor-rule' in flags, e7_document_rule='--e7-document-rule' in flags)


def engine_files():
    base = ROOT / ENGINE
    for f in sorted(base.rglob('*')):
        if f.is_file() and not SKIP_DIRS & set(f.relative_to(base).parts) and f.suffix != '.md':
            yield f


def changed_files(name):
    saved = {k: v for k, v in load_versions()[name]['files'].items() if k.startswith(ENGINE + '/')}
    now = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in engine_files()}
    return sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
