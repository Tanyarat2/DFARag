"""ESEC engine lock: is the classifier engine still exactly the locked version?

The lock file error_classification/conf/esec_engine_lock.json stores, for each locked version (esec_engine_v1,
esec_engine_v2), the engine options and the SHA-256 checksum of every engine file
(error_classification/evidence_staged_method/, excluding tests/, pilots/ and .md docs).
U1 (the B0 / B0+B1 / B0+B2 comparison) uses this to make sure every condition runs the same classifier.

  locked_options(name)            the engine options of that version (esec_engine_v2: all five ESEC options on)
  files_changed_since_lock(name)  engine files whose checksum differs from the lock (or were added/removed);
                                  empty list = engine unchanged
Old version names ours_v1 / ours_v2 (in runs saved before 2026-12-09) are accepted and mean the same versions.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = ROOT / 'error_classification/conf/esec_engine_lock.json'
ENGINE = 'error_classification/evidence_staged_method'
NOT_LOCKED_DIRS = {'tests', 'pilots', '__pycache__', 'docs'}
CURRENT = 'esec_engine_v2'
OLD_NAMES = {'ours_v1': 'esec_engine_v1', 'ours_v2': 'esec_engine_v2'}


def canonical(name):
    return OLD_NAMES.get(name, name)


def load_locks():
    return {k: v for k, v in json.loads(LOCK_FILE.read_text()).items() if k != 'about'}


def locked_options(name=CURRENT):
    lock = load_locks()[canonical(name)]
    if 'options' in lock:
        return dict(lock['options'])
    flags = set(lock.get('run_flags') or [])          # esec_engine_v1 was recorded as command-line flags
    return dict(max_passes=2, max_failures=16, unanswerable_shortcut='--unanswerable-shortcut' in flags,
                compact_primary_prompt='--compact-prompts' in flags, compact_generation_prompt='--compact-prompts' in flags,
                chunking_anchor_rule='--chunking-anchor-rule' in flags, e7_document_rule='--e7-document-rule' in flags)


def engine_files():
    base = ROOT / ENGINE
    for f in sorted(base.rglob('*')):
        if f.is_file() and not NOT_LOCKED_DIRS & set(f.relative_to(base).parts) and f.suffix != '.md':
            yield f


def files_changed_since_lock(name=CURRENT):
    locked = {k: v for k, v in load_locks()[canonical(name)]['files'].items() if k.startswith(ENGINE + '/')}
    now = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in engine_files()}
    return sorted(k for k in set(locked) | set(now) if locked.get(k) != now.get(k))
