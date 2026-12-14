"""Reclassify frozen native100 interviews with standard MESEC preparation + GPT-5.6.

No QG/native RAG calls. Never overwrite the source run or infer metadata from
human E labels. Preserve the CONVERSATIONAL exception under unchanged MESEC.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/question_generation/native100_r3_20261214'
EXP = ROOT / 'outputs/question_generation/native100_r3_mesec56_20261214'
REFERENCE = Path('/disk/sp2026rageval/ps/github_jaist/benchmark/mt-rag-benchmark/mtrag-human/generation_tasks/reference.jsonl')
REFERENCE_HASH = 'b3dde4076f9f692a99513e424a0a39f57591dbe45600a4c1017aaa7a7edcfaac'
MODEL = 'openai/gpt-5.6-luna'
WORKERS = 12


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def imports():
    sys.path[:0] = [str(EXP / '.engine'), str(EXP / '.runtime')]


def prepare():
    if EXP.exists():
        raise ValueError('Output exists; validate or resume it instead of preparing over it')
    assert read(SOURCE / 'completion.json')['complete'] is True
    assert sha(REFERENCE) == REFERENCE_HASH
    EXP.mkdir(mode=0o700)
    runtime = EXP / '.runtime'
    runtime.mkdir()
    # Freeze the actual engine code, including the original symlink's target.
    core = SOURCE / '.runtime/error_classification'
    for path in core.rglob('*'):
        if path.is_file() and (path.suffix in ('.py', '.yaml', '.yml') or path.parent == core / 'conf'):
            if '__pycache__' in path.parts:
                continue
            target = runtime / 'error_classification' / path.relative_to(core)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for package in ['Question_generation', 'failure_classification']:
        shutil.copytree(SOURCE / '.runtime' / package, runtime / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    engine = EXP / '.engine'
    engine.mkdir()
    for name in ['common.py', 'report.py', 'saved_metrics.py', 'publish.py']:
        shutil.copy2(SOURCE / '.engine' / name, engine / name)
    adapter = runtime / 'Question_generation/B2/run_mesec_matched.py'
    text = adapter.read_text()
    old = '    original_evidence_only=False,\n):'
    assert text.count(old) == 1
    text = text.replace(old, '    original_evidence_only=False,\n    prepared_case=None,\n):')
    old = '    case = build_mtrag_case_input(row_copy)\n    validate_mtrag_case(case)'
    assert text.count(old) == 1
    text = text.replace(old, '''    expected = build_mtrag_case_input(row_copy)
    case = copy.deepcopy(prepared_case) if prepared_case is not None else expected
    if prepared_case is not None:
        for field, value in expected.items():
            if field == 'pipeline_metadata':
                if any(case[field].get(k) != v for k, v in value.items()):
                    raise ValueError('Prepared case changes original pipeline metadata')
            elif case.get(field) != value:
                raise ValueError('Prepared case changes original execution: ' + field)
    validate_mtrag_case(case)''')
    adapter.write_text(text)
    imports()
    from Question_generation.B2.run_mesec_matched import exposure_proof, engine_identity
    from error_classification.evidence_staged_method.data.multiturn import load_mtrag_cases
    from error_classification.evidence_staged_method.answerability.metadata import verify_metadata
    from error_classification.evidence_staged_method.answerability.assessor import answerability_basis
    reference = EXP / 'reference_tasks/reference.jsonl'
    reference.parent.mkdir()
    shutil.copy2(REFERENCE, reference)
    rows, mapping, preserved = [], [], {}
    for i in range(1, 101):
        src = SOURCE / 'arms/b2/cases' / f'case_{i:03d}'
        dst = EXP / 'arms/b2/cases' / f'case_{i:03d}'
        dst.mkdir(parents=True)
        for name in ['diagnostic_results.json', 'intent.json', 'fairness_contract.json',
                     'condition_packet.json', 'model_usage.json', 'diagnostic_input.json']:
            if (src / name).exists():
                shutil.copy2(src / name, dst / name)
                preserved[str((dst / name).relative_to(EXP))] = sha(src / name)
        row = read(src / 'mesec_original_row.json')
        alias = row['case_id']
        canonical = f'{row["method"]}:{row["id"]}#{row["turn"]}'
        row['case_id'] = canonical
        proof = exposure_proof(row)
        if proof is not None:
            row['generator_history_evidence'] = proof
        rows.append(row)
        mapping.append({'case': i, 'query_id': alias, 'mesec_case_id': canonical})
        write(dst / 'mesec_original_row.json', row)
    write(EXP / 'normalized_original_rows.json', rows)
    # This is the normal MESEC loader, including its metadata attachment step.
    cases = load_mtrag_cases(EXP / 'normalized_original_rows.json', answerability_tasks=[reference])
    assert len(cases) == 100
    checks = []
    for i, case in enumerate(cases, 1):
        verification = verify_metadata(case)
        proof = case['pipeline_metadata']['answerability_provenance']
        assert proof['status'] == 'verified', (i, proof)
        raw = case['pipeline_metadata']['recorded_answerability']
        assert verification['status'] == 'verified' or (i == 15 and raw == 'CONVERSATIONAL')
        basis = answerability_basis(case)
        checks.append({'case': i, 'source_proof': proof['status'],
                       'metadata_status': verification['status'], 'raw_value': raw,
                       'effective_answerability': basis['answerability'], 'reason': basis['reason']})
        write(EXP / 'prepared_cases' / f'case_{i:03d}.json', case)
    write(EXP / 'classifier_inputs.json', cases)
    write(EXP / 'identity_mapping.json', mapping)
    shutil.copytree(SOURCE / 'cases', EXP / 'cases')
    shutil.copytree(SOURCE / 'arms/b1', EXP / 'arms/b1')
    shutil.copytree(SOURCE / 'frozen_gold', EXP / 'frozen_gold')
    for name in ['inputs.json', 'selection.json', 'semantic_taxonomy.json']:
        shutil.copy2(SOURCE / name, EXP / name)
    manifest = read(SOURCE / 'experiment_manifest.json')
    original_manifest_hash = sha(SOURCE / 'experiment_manifest.json')
    manifest.update(version='native100-r3-mesec56-metadata-v1', experiment_id=EXP.name,
                    model=MODEL, mesec_model=MODEL, workers=WORKERS,
                    source_experiment=SOURCE.name, classification_only=True,
                    source_manifest_sha256=original_manifest_hash,
                    source_model='openai/gpt-6-luna',
                    connection_policy='standard_loader_verified_current_task_metadata_v1',
                    dataset_reference_sha256=REFERENCE_HASH)
    identity = engine_identity()
    old = read(SOURCE / 'arms/b2/cases/case_003/classification_result.json')['experiment_settings']['engine_fingerprint']
    assert identity['canonical_source_fingerprint'] == old
    manifest['engine_fingerprint'] = old
    manifest['sha256'] = {}
    frozen = [p for p in runtime.rglob('*') if p.is_file() and p.suffix in ('.py', '.yaml', '.yml', '.json')]
    frozen += list(engine.glob('*.py')) + list((EXP / 'prepared_cases').glob('*.json'))
    frozen += [reference, EXP / 'normalized_original_rows.json', EXP / 'classifier_inputs.json', EXP / 'identity_mapping.json']
    frozen += [EXP / name for name in ['inputs.json', 'selection.json', 'semantic_taxonomy.json']]
    frozen += [EXP / name for name in preserved]
    frozen += list((EXP / 'cases').glob('*/*.json')) + list((EXP / 'arms/b1').rglob('*.json'))
    frozen += list((EXP / 'frozen_gold').rglob('*.json'))
    manifest['sha256'] = {str(p.relative_to(EXP)): sha(p) for p in frozen}
    write(EXP / 'experiment_manifest.json', manifest)
    write(EXP / 'source_preservation.json', preserved)
    write(EXP / 'metadata_preflight.json', {'passed': True, 'cases': 100,
          'source_proofs_verified': 100, 'effective_metadata_verified': 99,
          'unchanged_policy_exceptions': [{'case': 15, 'value': 'CONVERSATIONAL'}],
          'canonical_id_aliases': sum(x['query_id'] != x['mesec_case_id'] for x in mapping),
          'reference_sha256': REFERENCE_HASH, 'engine_fingerprint': old,
          'model': MODEL, 'workers': WORKERS, 'new_qg_calls': 0, 'new_rag_calls': 0,
          'case_checks': checks})
    write(EXP / 'completion.json', {'status': 'prepared_not_run', 'complete': False,
          'completed_by_condition': {'b0': 98, 'b1': 98, 'b2': 0}, 'total_jobs': 100, 'workers': WORKERS})
    from report import render
    render(EXP)
    print('PREPARED: 100 identical interviews; 100 verified source proofs, 99 supported metadata enums; unchanged CONVERSATIONAL exception; GPT-5.6; no API calls', flush=True)


def validate():
    imports()
    from Question_generation.B2.run_mesec_matched import engine_identity
    from error_classification.evidence_staged_method.answerability.metadata import verify_metadata
    manifest = read(EXP / 'experiment_manifest.json')
    if manifest.get('classification_driver_sha256'):
        assert sha(manifest['classification_driver_path']) == manifest['classification_driver_sha256']
    for name, expected in manifest['sha256'].items():
        assert sha(EXP / name) == expected, name
    for name, expected in read(EXP / 'source_preservation.json').items():
        assert sha(SOURCE / name) == expected, 'Source changed: ' + name
    assert sha(SOURCE / 'experiment_manifest.json') == manifest['source_manifest_sha256']
    assert engine_identity()['canonical_source_fingerprint'] == manifest['engine_fingerprint']
    for i in range(1, 101):
        case = read(EXP / 'prepared_cases' / f'case_{i:03d}.json')
        record = verify_metadata(case)
        assert record['status'] == 'verified' or (i == 15 and record['original_value'] == 'CONVERSATIONAL')
    assert manifest['model'] == MODEL
    return manifest


def publish():
    from report import render
    from publish import publish as export
    render(EXP)
    target = export(EXP)
    for name in ['metadata_preflight.json', 'identity_mapping.json', 'final_verification.json', 'source_preservation.json']:
        if (EXP / name).exists():
            shutil.copy2(EXP / name, target / name)
    (target / 'README.md').write_text(
        '# Native100 r3: corrected MESEC preparation + GPT-5.6\n\n'
        'Classification-only rerun of the exact saved native100 r3 interviews. '
        'No new QG or native RAG calls. Uses standard MESEC metadata preparation and '
        '`openai/gpt-5.6-luna`, with unchanged MESEC definitions/finalizer.\n\n'
        'Dataset reference hash matches the historical B0 provenance. All 100 source '
        'proofs verify; 99 metadata enums are supported. RAPTOR C72 T3 remains '
        '`CONVERSATIONAL` under the existing policy; no E9 label is forced.\n\n'
        'Historical B0/B1 from main are unchanged; common scores exclude the two '
        'missing main baselines. Follow-up verifier review flags are preserved.\n\n'
        f'Open http://127.0.0.1:8773/?run={EXP.name}&case=1&arm=b2\n')
    return target


def check_canary():
    validate()
    records = {}
    for i in [1, 2, 3, 15, 78]:
        result = read(EXP / 'arms/b2/cases' / f'case_{i:03d}' / 'classification_result.json')
        assert result['model'] == MODEL
        assessment = result['prediction']['answerability_assessment']
        basis = assessment['answerability_basis']
        assert basis['metadata_provenance']['status'] == 'verified'
        assert basis['metadata_status'] == ('invalid' if i == 15 else 'verified')
        records[i] = {'assessment_status': assessment['status'],
                      'effective_answerability': basis['answerability'],
                      'e9': result['prediction']['e9_assessment']['status']}
    assert records[1]['e9'] == 'no_failure'
    assert records[3]['assessment_status'] == 'completed'
    assert records[3]['effective_answerability'] == 'unanswerable'
    assert records[15]['effective_answerability'] == 'unknown'
    assert records[78]['effective_answerability'] == 'unknown'
    write(EXP / 'canary_verification.json', {'passed': True, 'cases': records, 'model': MODEL})
    print('PASS canary: verified answerable/unanswerable/partial metadata and unchanged policy exceptions',flush=True)


def run(indices):
    manifest = validate()
    from Question_generation.B2 import run_mesec_matched as adapter
    from Question_generation.B2.main_baselines import compact_mesec_prediction
    from report import render
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise ValueError('Expected inherited OpenRouter credentials')
    states, lock = {}, threading.RLock()
    started = time.time()

    def update(i=None, **values):
        with lock:
            if i is not None:
                states.setdefault(str(i), {}).update(values)
            completed = len(list((EXP / 'arms/b2/cases').glob('*/classification_result.json')))
            active = sum(v.get('state') == 'running' for v in states.values())
            errors = sum(v.get('state') == 'error' for v in states.values())
            write(EXP / 'experiment_progress.json', {'version': manifest['version'],
                  'workers': WORKERS, 'total_cases': 100, 'classification_only': True,
                  'completed_by_condition': {'b0': 98, 'b1': 98, 'b2': completed},
                  'completed_jobs': completed, 'running_jobs': active, 'error_jobs': errors,
                  'elapsed_seconds': int(time.time() - started), 'jobs': states})
            write(EXP / 'completion.json', {'status': 'running', 'complete': False,
                  'completed_by_condition': {'b0': 98, 'b1': 98, 'b2': completed},
                  'completed_jobs': completed, 'total_jobs': 100, 'workers': WORKERS})
            render(EXP)

    def job(i):
        folder = EXP / 'arms/b2/cases' / f'case_{i:03d}'
        if (folder / 'classification_result.json').exists():
            update(i, state='complete', reused=True)
            return
        case = read(EXP / 'prepared_cases' / f'case_{i:03d}.json')
        row = read(folder / 'mesec_original_row.json')
        packet = read(folder / 'condition_packet.json')
        record, = read(folder / 'diagnostic_results.json')
        original_only = not record['turns'] and bool(record.get('original_evidence_only_stop'))
        for attempt in range(1, 4):
            update(i, state='running', phase='mesec_classification', attempt=attempt,
                   mesec_case_id=case['case_id'])
            try:
                result = adapter.classify_case_with_mesec(
                    row, packet, 'b2', model=MODEL, api_base_url='https://openrouter.ai/api/v1',
                    key_env='OPENROUTER_API_KEY', cache_dir=EXP / '.mesec_request_cache',
                    checkpoint_dir=EXP / 'mesec_checkpoints', temperature_policy='send',
                    policy='native100_r3_mesec56_verified_metadata_v1',
                    engine_fingerprint=manifest['engine_fingerprint'],
                    original_evidence_only=original_only, prepared_case=case)
                assessment = result['prediction'].get('answerability_assessment') or {}
                basis = assessment.get('answerability_basis') or {}
                if i != 15 and basis.get('metadata_status') != 'verified':
                    raise ValueError('Classifier lost verified answerability provenance')
                result['prediction'] = compact_mesec_prediction(result['prediction'])
                result.pop('audit', None)
                result['mesec_case_id'] = result['case_id']
                result['case_id'] = record['query_id']
                result['experiment_settings'].update(connection_policy=manifest['connection_policy'],
                    source_experiment=SOURCE.name, source_interview_sha256=sha(folder / 'diagnostic_results.json'),
                    dataset_reference_sha256=REFERENCE_HASH, classification_only=True)
                write(folder / 'classification_result.json', result)
                update(i, state='complete', phase='complete',
                       e9_status=result['prediction'].get('e9_assessment', {}).get('status'))
                print('CLASSIFIED',i,result['prediction'].get('final_detection'),flush=True)
                return
            except Exception as error:
                status = getattr(error, 'status_code', None)
                permanent = isinstance(error, (ValueError, TypeError, KeyError, AssertionError)) or status in (400, 401, 402, 403, 404)
                update(i, state='error', error_type=type(error).__name__, error=str(error)[:500])
                print('CASE ERROR',i,type(error).__name__,str(error)[:250],flush=True)
                if permanent or attempt == 3:
                    return
                time.sleep(15)

    adapter.engine_identity()
    update()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for future in as_completed([pool.submit(job, i) for i in indices]):
            future.result()
    validate()
    count = len(list((EXP / 'arms/b2/cases').glob('*/classification_result.json')))
    write(EXP / 'completion.json', {'status': 'complete' if count == 100 else 'partial',
          'complete': count == 100, 'completed_by_condition': {'b0': 98, 'b1': 98, 'b2': count},
          'completed_jobs': count, 'total_jobs': 100, 'workers': WORKERS})
    if count == 100:
        write(EXP / 'final_verification.json', {'complete': True, 'completed_b2': 100,
              'saved_interviews_unchanged': True, 'source_run_unchanged': True,
              'verified_metadata_cases': 99, 'verified_source_proofs': 100,
              'unchanged_policy_exceptions': [15], 'model': MODEL,
              'engine_fingerprint': manifest['engine_fingerprint'], 'new_qg_calls': 0, 'new_rag_calls': 0})
    publish()
    print('FINISHED',count,'/100',flush=True)
    if any(v.get('state') == 'error' for v in states.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--check-canary', action='store_true')
    parser.add_argument('--cases', type=int, nargs='+')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    if args.validate:
        validate()
        print('PASS offline validation',flush=True)
    if args.run:
        run(args.cases or list(range(1, 101)))
    if args.check_canary:
        check_canary()
