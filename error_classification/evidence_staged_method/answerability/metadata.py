"""Verify current-task mtRAG answerability from explicit local dataset exports.

No previous documents, failure annotations, inference or implicit source search.
The source-file hash and exact task/prefix/reference binding are rechecked at use.
Hashes establish consistency with supplied local artifacts, not authentication.
"""
import copy
import hashlib
import json
from pathlib import Path

from ..data.reference_history import project_json, _target, _validate_record, _domain

POLICY = 'mtrag_current_task_answerability_provenance_v1'
# Relative recorded source paths are resolved from the project folder, not the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
VALUES = {'ANSWERABLE': 'answerable', 'UNANSWERABLE': 'unanswerable', 'PARTIAL': 'partially_answerable'}
FIELDS = {'conversation_id': None, 'task_id': None, 'turn': None, 'dataset': None,
          'Collection': None, 'Answerability': [None],
          'input': [{'speaker': None, 'text': None}], 'targets': [{'text': None}]}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def binding(case):
    meta = case.get('pipeline_metadata') or {}
    return digest({'case': {k: case.get(k) for k in ('case_id', 'turn_id', 'original_question',
        'original_rag_answer', 'gold_answer', 'conversation_history')},
        'identity': {k: meta.get(k) for k in ('dataset', 'corpus_domain', 'method', 'run', 'conversation_id',
            'target_turn', 'dataset_turn', 'task_id', 'recorded_answerability')}})


def _case_target(case, domain):
    m = case.get('pipeline_metadata') or {}
    if (m.get('dataset') != 'MTRAG' or case.get('case_id') !=
            str(m.get('method'))+':'+str(m.get('conversation_id'))+'#'+str(m.get('target_turn'))
            or str(case.get('turn_id')) != str(m.get('dataset_turn'))):
        return None, 'case_identity_mismatch'
    if _domain(m.get('corpus_domain')) is None or _domain(m.get('corpus_domain')) != _domain(domain):
        return None, 'case_corpus_domain_mismatch'
    return _target(dict(id=m.get('conversation_id'), task_id=m.get('task_id'), turn=m.get('target_turn'),
        dataset_turn=m.get('dataset_turn'), domain=domain, history=case.get('conversation_history'),
        question=case.get('original_question'), gold=case.get('gold_answer')))


def _matches(record, case, domain):
    target, error = _case_target(case, domain)
    if error: return error
    _, error = _validate_record(record, target, target['turn'])
    if error: return error
    answers = [a.get('text') for a in record.get('targets', []) if isinstance(a, dict)]
    if case.get('gold_answer') not in answers: return 'source_current_reference_mismatch'
    raw = case.get('pipeline_metadata', {}).get('recorded_answerability')
    if record.get('Answerability') != [raw]: return 'source_answerability_mismatch'
    return None


def attach_metadata(cases, sources):
    """Return new cases with proofs for current tasks only; never enrich history."""
    paths = [Path(p).resolve() for p in sources]
    if not paths or len(paths) != len(set(paths)): raise ValueError('Use distinct explicit answerability task sources')
    wanted = {c['pipeline_metadata'].get('task_id') for c in cases}
    indexed = {}
    for path in paths:
        content = path.read_bytes(); file_hash = hashlib.sha256(content).hexdigest()
        records = {}
        for number, line in enumerate(content.decode().splitlines(), 1):
            if not line.strip(): continue
            head = project_json(line, {'task_id': None})
            if head.get('task_id') not in wanted: continue
            record = project_json(line, FIELDS)
            records.setdefault(record['task_id'], []).append((number, record))
        indexed[path] = (file_hash, records)
    result = copy.deepcopy(cases)
    for case in result:
        meta = case['pipeline_metadata']; evidence = []; errors = []
        for path, (file_hash, records) in indexed.items():
            found = records.get(meta.get('task_id'), [])
            if len(found) != 1:
                errors.append('missing_or_ambiguous_current_task:' + str(path)); continue
            line, record = found[0]; domain = _domain(record.get('Collection'))
            error = _matches(record, case, domain)
            if error: errors.append(error); continue
            evidence.append(dict(path=str(path), sha256=file_hash, line=line, record_sha256=digest(record),
                task_id=record['task_id'], collection=record['Collection'], dataset=record['dataset']))
        meta['answerability_provenance'] = dict(policy=POLICY, binding=binding(case),
            status='verified' if not errors and len(evidence) == len(paths) else 'unverified',
            sources=evidence, errors=errors)
    return result


def verify_metadata(case):
    """Require real matching source records; a caller's verified flag is insufficient."""
    meta = case.get('pipeline_metadata') or {}; raw = meta.get('recorded_answerability')
    proof = meta.get('answerability_provenance')
    base = dict(original_value=copy.deepcopy(raw), provenance=copy.deepcopy(proof))
    if raw is None: return dict(base, status='missing', errors=['Dataset answerability metadata is missing'])
    if not isinstance(raw, str) or raw not in VALUES:
        return dict(base, status='invalid', errors=['Invalid mtRAG answerability value; expected ANSWERABLE, UNANSWERABLE or PARTIAL'])
    if not isinstance(proof, dict) or proof.get('policy') != POLICY or proof.get('binding') != binding(case):
        return dict(base, status='unverified', errors=['Missing or mismatched current-task answerability provenance'])
    sources = proof.get('sources')
    if proof.get('status') != 'verified' or not isinstance(sources, list) or not sources:
        return dict(base, status='unverified', errors=proof.get('errors') or ['Current-task source verification is incomplete'])
    errors = []; seen = set()
    for source in sources:
        try:
            path = (PROJECT_ROOT / source['path']).resolve()
            if path in seen: raise ValueError('Duplicate answerability source')
            seen.add(path)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != source['sha256']: raise ValueError('Answerability source file changed')
            line = source['line']
            if type(line) is not int or line < 1: raise ValueError('Invalid source line')
            record = project_json(content.decode().splitlines()[line-1], FIELDS)
            if (digest(record) != source['record_sha256'] or record.get('task_id') != source.get('task_id')
                    or record.get('Collection') != source.get('collection') or record.get('dataset') != source.get('dataset')):
                raise ValueError('Answerability source record changed')
            error = _matches(record, case, _domain(record.get('Collection')))
            if error: raise ValueError(error)
        except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
            errors.append(str(error))
    return dict(base, status='unverified' if errors else 'verified', errors=errors,
        answerability=None if errors else VALUES[raw])
