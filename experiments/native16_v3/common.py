"""Shared immutable identities, atomic checkpoints and the V3 protocol."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

VERSION = 'native16-v3.1-fair-diagnostics'
ACTIVE_CODES = ('E2', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10', 'E12', 'E13', 'E14', 'E15', 'E16')
ARMS = ('b1', 'b2')
BUDGET = {'max_answered_probes': 6, 'min_answered_probes': 1,
    'max_planning_requests': 18, 'max_question_reviews': 36,
    'max_original_scope_checks': 36, 'max_fresh_answer_checks': 12,
    'max_intervention_groups': 1, 'max_replay_generations': 3,
    'max_classification_requests': 4}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def labels(result):
    return set((result or {}).get('supported_failures', []))


def score(rows, key):
    tp = fp = fn = 0
    for row in rows:
        gold = set(row['gold']) & set(ACTIVE_CODES)
        pred = set(row[key]) & set(ACTIVE_CODES)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    return dict(cases=len(rows), tp=tp, fp=fp, fn=fn,
        precision=tp/(tp+fp) if tp+fp else 0,
        recall=tp/(tp+fn) if tp+fn else 0,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
