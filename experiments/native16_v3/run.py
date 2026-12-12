"""Run the frozen static/adaptive V3 experiment with six whole-case workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError
import fcntl
from pathlib import Path
import random
import signal
import sys
import threading
import time

from common import ACTIVE_CODES, ARMS, BUDGET, VERSION, digest, filehash, read, write


def validate_frozen(exp):
    manifest = read(exp/'experiment_manifest.json')
    for relative, expected in manifest['sha256'].items():
        if filehash(exp/relative) != expected:
            raise ValueError('Frozen experiment file changed: '+relative)
    if manifest['workers'] != 6 or manifest['budget_per_condition_case'] != BUDGET or manifest['active_codes'] != list(ACTIVE_CODES):
        raise ValueError('Runtime protocol differs from manifest')
    return manifest


def run(exp, execute=False):
    manifest = validate_frozen(exp)
    sys.path.insert(0, str(exp/'.runtime'))
    from Question_generation.B2 import live_pilot as pilot
    from failure_classification.errorclassification.api.client import ClassifierRunner
    from api import Model, ContractError
    from classify import classify
    from interview import get_intent, interview
    from replay import run_replay
    from report import render
    import os

    cases = read(exp/'inputs.json')
    definitions = read(exp/'semantic_taxonomy.json')
    states, mutex, stop = {}, threading.RLock(), threading.Event()
    intent_locks = {i: threading.Lock() for i in range(1,17)}
    started = time.time()

    def update(key=None, **fields):
        with mutex:
            if key is not None:
                previous = states.get(key, {})
                if fields.get('state') == 'complete':
                    previous = {k: v for k, v in previous.items() if not k.startswith('error')}
                states[key] = {**previous, **fields, 'updated_at_unix': time.time()}
            counts = {arm: sum((exp/'arms'/arm/'cases'/f'case_{i:03d}'/'classification_result.json').is_file()
                       for i in range(1,17)) for arm in ARMS}
            progress = {'version': VERSION, 'workers': 6, 'gpu_stage_concurrency': 1,
                'total_cases': 16, 'total_jobs': 32, 'completed_by_condition': counts,
                'completed_jobs': sum(counts.values()), 'elapsed_seconds': round(time.time()-started),
                'running_jobs': sum(s.get('state') == 'running' for s in states.values()),
                'error_jobs': sum(s.get('state') == 'error' for s in states.values()), 'jobs': dict(states)}
            write(exp/'experiment_progress.json', progress)
            try:
                render(exp, progress)
            except Exception as error:
                write(exp/'reporting_error.json', {'error_type': type(error).__name__, 'message': str(error), 'recoverable': True})
                print('REPORT WARNING:', type(error).__name__, str(error), flush=True)
            return progress

    update()
    if not execute:
        if not (exp/'report/index.html').is_file():
            raise ValueError('Offline report failed its preflight')
        print('PASS: frozen V3, 16 identical cases, B1+B2, six workers, shared budgets/verifier/semantic classifier; no inference.', flush=True)
        return
    options = pilot.client_options()
    if options['base_url'].rstrip('/') != 'https://openrouter.ai/api/v1' or not os.environ.get('OPENROUTER_API_KEY'):
        raise ValueError('Expected inherited OpenRouter credentials/destination')
    # Check all native dependencies and immutable stage sources before paid calls.
    native_identity = pilot.extra_runtime_manifest(cases)
    from types import SimpleNamespace
    native_identity.update(pilot.runtime_manifest(SimpleNamespace(native_root=pilot.NATIVE,
        mpnet=pilot.MPNET, qwen=pilot.QWEN, bge=pilot.BGE)))
    write(exp/'native_runtime_identity.json', native_identity)
    reuse_parent = Path(manifest['native_cache_parent']) if manifest.get('native_cache_parent') else None
    if reuse_parent is not None and read(reuse_parent/'native_runtime_identity.json') != native_identity:
        raise ValueError('Native external assets changed; cannot reuse smoke outputs')
    cache_identity_experiment = manifest.get('cache_identity_experiment', manifest['experiment_id'])
    env = pilot.worker_environment(exp/'worker_cache')
    env.update(HF_HOME=str(exp/'worker_cache/huggingface'),
        HF_MODULES_CACHE=str(exp/'worker_cache/huggingface/modules'),
        HF_DATASETS_CACHE=str(exp/'worker_cache/huggingface/datasets'),
        TORCH_HOME=str(exp/'worker_cache/torch'), TRITON_CACHE_DIR=str(exp/'worker_cache/triton'),
        CUDA_CACHE_PATH=str(exp/'worker_cache/cuda'), NUMBA_CACHE_DIR=str(exp/'worker_cache/numba'),
        TORCH_EXTENSIONS_DIR=str(exp/'worker_cache/torch_extensions'))
    gpu = pilot.GPUQueue(stop, retry_delay=30, wait=True)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    class Runner(ClassifierRunner):
        def build_chat_completion_arguments(self, prompt, max_completion_tokens, temperature, json_mode=False):
            result = super().build_chat_completion_arguments(prompt, max_completion_tokens, temperature, json_mode)
            result['reasoning_effort'] = 'low'
            return result

    def model_for(folder, identity):
        runner = Runner(manifest['model'], {}, {}, api_base_url=options['base_url'],
            api_key_env='OPENROUTER_API_KEY', cache_namespace='v3_'+digest(identity)[:24],
            cache_path=exp/'.request_cache'/f'{digest(identity)}.json')
        return Model(runner, folder, stop=stop.is_set)

    def shared_intent(i, case):
        folder = exp/'shared'/f'case_{i:03d}'
        with intent_locks[i]:
            path = folder/'intent.json'
            if path.exists():
                from contracts import validate_intent
                return validate_intent(read(path), case)
            model = model_for(folder/'.model', [cache_identity_experiment, i, 'shared_intent'])
            try:
                intent = get_intent(case, model)
                write(path, intent)
                return intent
            finally:
                model.runner.client.close()

    def job(arm, i):
        key = f'{arm}_case_{i:03d}'
        case = read(exp/'classifier_bases'/f'case_{i:03d}.json')
        meta = cases[i-1]
        folder = exp/'arms'/arm/'cases'/f'case_{i:03d}'
        for attempt in range(1,4):
            if stop.is_set():
                update(key, state='stopped', phase='stopped')
                return
            update(key, state='running', phase='shared_intent', attempt=attempt,
                method=meta['source_method'], conversation=meta['conversation_number'], turn=meta['original_turn'])
            model = model_for(folder/'.model', [cache_identity_experiment, arm, i])
            def progress(**fields):
                if stop.is_set():
                    raise CancelledError('Run stopped')
                update(key, state='running', **fields)
            try:
                intent = shared_intent(i, case)
                write(folder/'intent.json', intent)
                progress(phase='static_precommit' if arm == 'b1' else 'adaptive_question_generation')
                def factory():
                    native = pilot.NativeAnswerer(meta, folder, env, gpu, options)
                    if reuse_parent is None:
                        return native
                    from native_cache import NativeStageCache
                    return NativeStageCache(native, meta, folder,
                        reuse_parent/'arms'/arm/'cases'/f'case_{i:03d}', pilot)
                record = interview(case, meta, intent, arm, folder, model, factory, progress)
                write(folder/'fairness_contract.json', record['fairness_contract'])
                replay = run_replay(case, meta, record, folder, model, pilot, env, gpu, options, progress)
                progress(phase='failure_classification')
                result = classify(case, intent, record, replay, model, definitions, folder/'classification_result.json')
                write(folder/'model_usage.json', {'requests_by_role': {role: sum(e['role'] == role for e in model.ledger)
                    for role in {e['role'] for e in model.ledger}}, 'api_calls_this_attempt': model.runner.api_calls,
                    'cache_hits_this_attempt': model.runner.cache_hits, 'token_usage_this_attempt': model.runner.usage})
                update(key, state='complete', phase='complete', probes=len(record['turns']),
                    labels=result['prediction']['supported_failures'])
                print(f'CLASSIFIED {arm.upper()} case_{i:03d} {meta["source_method"]} {meta["conversation_number"]}: {result["prediction"]["supported_failures"]}', flush=True)
                return
            except CancelledError:
                update(key, state='stopped', phase='stopped')
                return
            except Exception as error:
                status = getattr(error, 'status_code', None)
                fatal = status in (400,401,402,403,404) or isinstance(error, pilot.FatalRunError)
                permanent = isinstance(error, (ContractError, ValueError, TypeError, KeyError, AssertionError))
                update(key, state='error', phase='stopped' if fatal or permanent or attempt == 3 else 'retry_pending',
                    error_type=type(error).__name__, error=str(error)[:500], http_status=status)
                print(f'JOB ERROR {key}: {type(error).__name__}; status={status}; inspect checkpoints', flush=True)
                if fatal:
                    stop.set()
                if fatal or permanent or attempt == 3:
                    return
                if stop.wait(30):
                    return
            finally:
                model.runner.client.close()

    with (exp/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(exp/'completion.json', {'status': 'running', 'completed_jobs': 0, 'total_jobs': 32, 'workers': 6})
        # Reproducible randomization balances arm order without selecting on outcomes.
        jobs = [(arm, i) for i in range(1,17) for arm in ARMS]
        random.Random(20261212).shuffle(jobs)
        write(exp/'job_order.json', jobs)
        print('RUN V3: 32 condition jobs, 6 workers, B1 static / B2 adaptive, exclusive GPU stages.', flush=True)
        with ThreadPoolExecutor(max_workers=6, thread_name_prefix='v3-case') as pool:
            futures = [pool.submit(job, arm, i) for arm, i in jobs]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    stop.set()
                    print('UNHANDLED JOB ERROR:', type(error).__name__, flush=True)
        validate_frozen(exp)
        counts = update()['completed_by_condition']
        complete = all(counts[arm] == 16 for arm in ARMS)
        write(exp/'completion.json', {'status': 'complete' if complete else 'incomplete', 'complete': complete,
            'completed_by_condition': counts, 'completed_jobs': sum(counts.values()), 'total_jobs': 32,
            'workers': 6, 'gold_changed': False, 'historical_b0_changed': False})
        update()
        if not complete:
            raise SystemExit('Incomplete V3: checkpoints retained; inspect per-job errors before resuming.')
        print('ALL DONE: B1 16/16 and B2 16/16; original Gold/B0/V2 preserved.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    try:
        run(experiment, args.run)
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        counts = {arm: len(list((experiment/'arms'/arm/'cases').glob('*/classification_result.json'))) for arm in ARMS}
        write(experiment/'completion.json', {'status': 'incomplete', 'complete': False,
            'completed_by_condition': counts, 'completed_jobs': sum(counts.values()),
            'total_jobs': 32, 'error_type': type(error).__name__, 'workers': 6})
        try:
            sys.path.insert(0, str(experiment/'.runtime'))
            from report import render
            render(experiment)
        except Exception:
            pass
        raise
