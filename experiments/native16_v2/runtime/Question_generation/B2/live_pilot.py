"""Run selected native RAG cases concurrently and retry unfinished checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import build_opener, ProxyHandler

from . import dynamic_followup_q as b2
from .api_client import client_options
from .live_raptor import (BASE, WORKSPACE, NATIVE, QWEN, MPNET, BGE, answer_history,
                          check_gpu_memory, freeze, read, runtime_manifest, sha, worker_environment)
from .pilot_cases import prepare_cases


ROOT = Path(__file__).resolve().parents[2]
HIPPO_PYTHON = WORKSPACE / '.venv-hipporag2/bin/python'
NV_EMBED = WORKSPACE / '.hf-cache/hub/models--nvidia--NV-Embed-v2/snapshots/3fa59658547db50a1e8e3346cf057fd0c77ed6ef'
SELFRAG = WORKSPACE.parent / 'models/.model_cache/models--selfrag--selfrag_llama2_7b/snapshots/190261383b0779ff66d2f95a73c7ad267d94b820'


class FatalRunError(RuntimeError):
    """A configuration/authentication error that must not be retried indefinitely."""


class GPUQueue:
    def __init__(self, stop, retry_delay=30, wait=True):
        self.stop, self.retry_delay, self.wait = stop, retry_delay, wait
        self.mutex = threading.Lock()
        device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
        tag = ''.join(c for c in device if c.isalnum() or c == '-')
        self.path = Path(tempfile.gettempdir()) / f'dfarag-native-gpu-{os.getuid()}-{tag}.lock'

    @contextmanager
    def slot(self):
        with self.mutex, self.path.open('a') as lock:
            while not self.stop.is_set():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if not self.wait:
                        raise RuntimeError('Another native pilot holds the GPU queue')
                    self.stop.wait(1)
            if self.stop.is_set():
                raise CancelledError('Run stopped')
            try:
                while not self.stop.is_set():
                    try:
                        check_gpu_memory()
                        break
                    except ValueError as error:
                        if not self.wait or 'GPU is busy' not in str(error):
                            raise
                        print(f'{error} Waiting {self.retry_delay:g}s.', flush=True)
                        self.stop.wait(self.retry_delay)
                if self.stop.is_set():
                    raise CancelledError('Run stopped')
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def ready(self):
        # Release ownership while the case makes its OpenRouter planning calls.
        with self.slot():
            pass


@contextmanager
def hippo_server(probe, env, stop):
    opener = build_opener(ProxyHandler({}))
    url = 'http://127.0.0.1:8018/v1/models'
    try:
        with opener.open(url, timeout=2):
            raise FatalRunError('Port 8018 is already in use; cannot own the native HippoRAG server')
    except OSError:
        pass
    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
               '--model', str(QWEN), '--served-model-name', 'Qwen3-8B-local',
               '--host', '127.0.0.1', '--port', '8018', '--dtype', 'bfloat16',
               '--enable-sleep-mode', '--enforce-eager', '--gpu-memory-utilization', '0.90',
               '--max-model-len', '32768', '--max-num-seqs', '16',
               '--no-enable-log-requests', '--disable-uvicorn-access-log']
    with (probe / 'hippo-server.log').open('a', encoding='utf-8') as log:
        process = subprocess.Popen(command, env={**env, 'VLLM_SERVER_DEV_MODE': '1'},
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 360
            while time.monotonic() < deadline:
                if stop.is_set():
                    raise CancelledError('Run stopped')
                if process.poll() is not None:
                    raise RuntimeError(f'Native HippoRAG server failed; inspect {probe / "hippo-server.log"}')
                try:
                    with opener.open(url, timeout=2) as response:
                        models = json.load(response)
                    if not any(m.get('id') == 'Qwen3-8B-local' for m in models.get('data', [])):
                        raise FatalRunError('Unexpected model at native HippoRAG server')
                    break
                except OSError:
                    stop.wait(1)
            else:
                raise RuntimeError('Native HippoRAG server startup timed out')
            yield
        finally:
            # This process group was created above; never stop an existing service.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


def stage_ready(stage, path, task_id):
    try:
        rows = ([read(path)] if stage == 'answer' else [
            json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()])
    except (ValueError, OSError):
        return False
    if len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get('task_id') != task_id:
        return False
    row = rows[0]
    if stage == 'rewrite':
        return row.get('status') == 'rewritten' and bool(row.get('retrieval_query'))
    if stage == 'answer':
        return row.get('status') == 'answered' and bool(row.get('answer'))
    return (row.get('retrieval_status') == 'retrieved' and bool(row.get('candidates'))
            and (stage == 'retrieve' or bool(row.get('selected_passages'))))


class NativeAnswerer:
    def __init__(self, case, case_dir, env, gpu, options):
        self.case, self.case_dir, self.env, self.gpu, self.options = case, case_dir, env, gpu, options

    def __call__(self, question):
        record, = read(self.case_dir / 'diagnostic_results.json')
        if record['query_id'] != self.case['query_id']:
            raise ValueError('Checkpoint belongs to another native case')
        number = len(record['turns']) + 1
        root = self.case_dir / 'probes' / f'probe_{number:03d}'
        root.mkdir(parents=True, exist_ok=True)
        method = self.case['backend']
        request = {'task_id': f'{self.case["query_id"]}:b2:{number}', 'question': question,
                   'history': answer_history(self.case, record['turns']), 'backend': method,
                   'mtrag_fallback': self.case['mtrag_fallback'],
                   **{k: self.case[k] for k in ('answer_variant', 'answer_system_prompt') if k in self.case}}
        freeze(root / 'request.json', request)
        users = [m['content'] for m in request['history'] if m['role'] == 'user'] + [question]
        freeze(root / 'inputs.json', [{'task_id': request['task_id'],
            'conversation_id': self.case['conversation_id'], 'turn': len(users),
            'dataset_turn': len(users), 'domain': self.case['domain'],
            'user_history': users, 'raw_user_query': question}])
        freeze(root / 'source_audit.json', {method: {'task_ids': [request['task_id']]}})
        if method == 'raptor':
            link = root / 'assets'
            if not link.exists():
                link.symlink_to(NATIVE / 'assets', target_is_directory=True)
            if link.resolve() != (NATIVE / 'assets').resolve():
                raise ValueError('Unexpected RAPTOR assets mount')
        stages = [('rewrite', 'rewrites.jsonl'), ('retrieve',
                   'retrieval.jsonl' if method == 'raptor' else f'{method}.retrieval.jsonl')]
        if method != 'raptor':
            stages.append(('rerank', f'{method}.reranked.jsonl'))
        stages.append(('answer', 'answer.json'))
        for stage, filename in stages:
            cached = root / filename
            if stage_ready(stage, cached, request['task_id']):
                continue
            if cached.exists():
                cached.rename(cached.with_name(f'{cached.stem}.failed-{time.time_ns()}{cached.suffix}'))
            with self.gpu.slot():
                self.execute_stage(root, stage, method)
            if not stage_ready(stage, cached, request['task_id']):
                raise RuntimeError(f'{method} {stage} incomplete; inspect {cached}')
        filename = 'retrieval.jsonl' if method == 'raptor' else f'{method}.reranked.jsonl'
        trace, = [json.loads(line) for line in (root / filename).read_text(encoding='utf-8').splitlines() if line.strip()]
        answer = read(root / 'answer.json')
        query_cache = root / 'vector-query-cache.openrouter.json'
        return {'answer': answer['answer'], 'answer_mode': 'live_native_rag',
                'backend': method, 'source_method': self.case['source_method'], 'fresh_retrieval': True,
                'retrieved_candidates': trace['candidates'],
                'generation_context': [{'chunk_id': p['id'], 'text': p['text']}
                                       for p in answer['generation_passages']],
                'pipeline_metadata': {'retrieval_query': trace['retrieval_query'],
                    'index': trace.get('index'), 'reranker': trace['reranker'],
                    'answer_model': answer['answer_model'], 'answer_history': answer['answer_history'],
                    'generation_attempts': answer['attempts'],
                    **({'query_embedding_transport': read(query_cache)['identity']} if query_cache.exists() else {})}}

    def execute_stage(self, root, stage, method):
        python = HIPPO_PYTHON if method == 'hipporag2' and stage == 'retrieve' else Path(sys.executable)
        env = dict(self.env)
        env['TIKTOKEN_CACHE_DIR'] = str(BASE / 'mtrag-rerun/tiktoken')
        if method == 'hipporag2' and stage == 'retrieve':
            env['PYTHONPATH'] = str(NATIVE) + os.pathsep + str(BASE / 'mtrag-rerun/raptor-deps')
        if method == 'vector' and stage == 'retrieve':
            env['OPENROUTER_API_KEY'] = self.options['api_key']
            env['OPENAI_BASE_URL'] = self.options['base_url']
        command = [str(python), '-B', '-m', 'Question_generation.B2.native_pilot_worker',
                   stage, '--probe-dir', str(root), '--native-root', str(NATIVE)]
        error_path = root / 'worker_error.json'
        if error_path.exists():
            error_path.unlink()
        print(f'  {self.case["source_method"]} {self.case["conversation_number"]} '
              f'T{self.case["original_turn"]}: {stage}; log: {root / (stage + ".log")}', flush=True)

        def invoke():
            with (root / (stage + '.log')).open('a', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                error = read(error_path) if error_path.exists() else {}
                message = f'{method} {stage} failed; inspect {root / (stage + ".log")}'
                if error.get('status_code') in (400, 401, 402, 403, 404):
                    raise FatalRunError(message + f' (provider status {error["status_code"]})')
                raise RuntimeError(message)

        if method == 'hipporag2' and stage == 'retrieve':
            with hippo_server(root, self.env, self.gpu.stop):
                invoke()
        else:
            invoke()


def case_path(output, index):
    return output / 'cases' / f'case_{index:03d}'


def case_done(folder):
    path = folder / 'diagnostic_results.json'
    if not path.exists():
        return False
    record, = read(path)
    return (record.get('status') == 'complete'
            and len(record.get('turns', [])) >= record.get('min_questions', 1)
            and all(isinstance(t.get('question'), str) and t['question'].strip()
                    and isinstance(t.get('response'), str) and t['response'].strip()
                    and (t.get('question_review') or {}).get('accepted') is True for t in record.get('turns', []))
            and not record.get('pending_question') and not record.get('diagnostics_partial'))


def collect_results(output, cases):
    rows, usage = [], []
    for i, case in enumerate(cases, 1):
        folder = case_path(output, i)
        path = folder / 'diagnostic_results.json'
        records = read(path) if path.exists() else [{
            **case, 'rag_answer': case['original_rag_answer'], 'status': 'prepared', 'turns': []}]
        rows.extend({**r, **{k: case[k] for k in ('conversation_id', 'conversation_number',
                    'original_turn', 'source_method')}, 'answer_mode': 'live_native_rag'} for r in records)
        if (folder / 'usage_attempts.json').exists():
            usage.append({'query_id': case['query_id'], 'attempts': read(folder / 'usage_attempts.json')})
    b2._write_json(output / 'diagnostic_results.json', rows)
    b2._write_json(output / 'conversations.json', [
        {'conversation_id': cid, 'answer_mode': 'live_native_rag',
         'failed_turns': [r for r in rows if r['conversation_id'] == cid]}
        for cid in dict.fromkeys(r['conversation_id'] for r in rows)])
    b2._write_json(output / 'qa_results.json', [
        {'query_id': r['query_id'], 'source_method': r['source_method'],
         'conversation_number': r['conversation_number'], 'original_turn': r['original_turn'],
         'original_question': r['question'], 'original_answer': r['rag_answer'],
         'status': r['status'], 'partial': bool(r.get('diagnostics_partial')), 'fresh_retrieval': True,
         'completion_outcome': ('no_question_generated' if r['status'] == 'complete' and not r['turns']
                                and not r.get('diagnostics_partial') else r['status']),
         'diagnostic_qa': [{'question': t['question'], 'answer': t['response'],
                            'category': t['category']} for t in r['turns']]} for r in rows])
    b2._write_json(output / 'usage_attempts.json', usage)
    b2._write_json(output / 'summary.json', {
        'mode': 'live_native_rag', 'selected_cases': len(cases),
        'completed_cases': sum(case_done(case_path(output, i)) for i in range(1, len(cases) + 1)),
        'cases_with_answers': sum(bool(r['turns']) for r in rows),
        'cases_without_questions': [r['query_id'] for r in rows if r['status'] == 'complete'
                                    and not r['turns'] and not r.get('diagnostics_partial')],
        'completed_probes': sum(len(r['turns']) for r in rows),
        'unfinished_cases': [c['query_id'] for i, c in enumerate(cases, 1)
                             if not case_done(case_path(output, i))]})
    from .build_viewer import build_report
    build_report(output, refresh_index=False)


def run_case(index, case, args, options, env, gpu):
    folder = case_path(args.output_dir, index)
    if case_done(folder):
        return
    path = folder / 'diagnostic_results.json'
    if path.exists():
        records = read(path)
        # Continue a draft-exhausted or empty interview without discarding accepted probes.
        records[0]['status'] = 'in_progress'
        for key in ('diagnostics_partial', 'diagnostic_error', 'termination_reason', 'stop_reason'):
            records[0].pop(key, None)
        b2._write_json(path, records)
    from openai import OpenAI
    with OpenAI(**options) as client:
        runner = b2.DiagnosticModelRunner(client, args.model, args.model,
            reasoning_effort=args.reasoning_effort, max_questions=args.max_questions)
        freeze(folder / 'model_settings.json', runner.model_settings)
        usage_path = folder / 'usage_attempts.json'
        usage = read(usage_path) if usage_path.exists() else []
        usage.append(runner.usage)
        runner.on_usage = lambda _: b2._write_json(usage_path, usage)
        try:
            # An accepted pending question can resume without another paid planning call.
            gpu.ready()
            answerer = NativeAnswerer(case, folder, env, gpu, options)
            b2.run_dynamic_method([case], runner.generate_text, answerer, folder,
                generation_model=args.model, review_question=runner.review_question,
                reviewer_model=args.model, model_settings=runner.model_settings,
                max_questions=args.max_questions)
        finally:
            b2._write_json(usage_path, usage)


def run_queue(cases, args, attempt, stop, report):
    status_path = args.output_dir / 'retry_status.json'
    statuses = read(status_path) if status_path.exists() else {}
    for i, case in enumerate(cases, 1):
        if case_done(case_path(args.output_dir, i)):
            statuses[case['query_id']] = {**statuses.get(case['query_id'], {}), 'state': 'complete'}
    b2._write_json(status_path, statuses)
    round_number = 0
    while not stop.is_set():
        pending = [(i, c) for i, c in enumerate(cases, 1) if not case_done(case_path(args.output_dir, i))]
        if not pending:
            return True
        round_number += 1
        print(f'Round {round_number}: {len(pending)} unfinished cases, workers={args.workers}', flush=True)
        fatal = None
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix='native-case') as pool:
            # Interleave methods while keeping the case numbers and report order stable.
            groups = {}
            for item in pending:
                groups.setdefault(item[1].get('backend', ''), []).append(item)
            ordered = []
            while any(groups.values()):
                for group in groups.values():
                    if group:
                        ordered.append(group.pop(0))
            futures = {pool.submit(attempt, i, c): (i, c) for i, c in ordered}
            try:
                for future in as_completed(futures):
                    i, case = futures[future]
                    try:
                        future.result()
                        state = 'complete' if case_done(case_path(args.output_dir, i)) else 'unfinished'
                        statuses[case['query_id']] = {'state': state, 'round': round_number}
                    except Exception as error:
                        status = getattr(error, 'status_code', None)
                        statuses[case['query_id']] = {'state': 'error', 'round': round_number,
                                                      'error_type': type(error).__name__, 'status_code': status}
                        print(f'  {case["source_method"]} {case["conversation_number"]} '
                              f'T{case["original_turn"]}: {type(error).__name__}', flush=True)
                        if isinstance(error, (FatalRunError, ValueError)) or status in (400, 401, 402, 403, 404):
                            fatal = error
                            stop.set()
                            for queued in futures:
                                queued.cancel()
                    b2._write_json(args.output_dir / 'retry_status.json', statuses)
                    report()
            except BaseException:
                # Signal waiting GPU workers before the executor waits for them to exit.
                stop.set()
                for queued in futures:
                    queued.cancel()
                raise
        if fatal is not None:
            raise FatalRunError('Stopped on a configuration, data or provider authentication/quota error. '
                                'Completed checkpoints are retained; inspect retry_status.json.') from fatal
        pending = [c for i, c in enumerate(cases, 1) if not case_done(case_path(args.output_dir, i))]
        if not pending:
            return True
        if not args.retry_until_complete or (args.max_rounds and round_number >= args.max_rounds):
            return False
        print(f'{len(pending)} cases remain; retrying in {args.retry_delay:g}s. Ctrl+C keeps checkpoints.', flush=True)
        stop.wait(args.retry_delay)
    return False


def extra_runtime_manifest(cases):
    files = [NATIVE / 'scripts/mtrag_history_remaining.py',
             NATIVE / 'srcs/rag/openai_vector.py', NATIVE / 'srcs/rag/hipporag2_local.py']
    for case in cases:
        method, domain = case['backend'], case['domain']
        if method == 'vector':
            index = BASE / 'mtrag-rerun/assets/vector' / domain
            files += [index / name for name in ('index.faiss', 'metadata.jsonl', 'config.json')]
        elif method == 'selfrag':
            index = WORKSPACE / 'outputs/indexes/selfrag' / domain
            files += [index / name for name in ('index.faiss', 'metadata.jsonl', 'config.json')]
            files += [SELFRAG / 'config.json']
        elif method == 'hipporag2':
            snapshots = [p for p in (BASE / 'mtrag-rerun/hipporag-runtime' / domain).iterdir()
                         if p.is_dir() and (p / 'ready').is_file()]
            if len(snapshots) != 1 or not HIPPO_PYTHON.is_file():
                raise ValueError(f'Missing native HippoRAG snapshot/environment for {domain}')
            files += [snapshots[0] / 'index_manifest.json', snapshots[0] / 'graph.pickle', NV_EMBED / 'config.json']
    result = {}
    for path in dict.fromkeys(files):
        if not path.is_file():
            raise ValueError(f'Missing native asset: {path}')
        # Hash manifests/code; retain size+mtime identity for large immutable indexes.
        result[str(path)] = (sha(path) if path.suffix in ('.json', '.py') else
                             {'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns})
    return result


def import_raptor_checkpoints(source, output, cases, args):
    if source is None:
        return
    with (source / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Stop the earlier RAPTOR run before importing its checkpoints') from None
        _import_raptor_checkpoints(source, output, cases, args)


def _import_raptor_checkpoints(source, output, cases, args):
    original = read(source / 'manifest.json')
    expected = {name: sha(Path(__file__).with_name(name))
                for name in ('live_raptor.py', 'native_raptor_worker.py', 'dynamic_followup_q.py')}
    if (original.get('implementation_sha256') != expected or original.get('model') != args.model
            or original.get('max_questions') != args.max_questions
            or original.get('reasoning_effort') != args.reasoning_effort):
        raise ValueError('Earlier RAPTOR checkpoint settings/code differ; cannot import automatically')
    current_runtime = read(output / 'manifest.json')['native_runtime']
    if any(current_runtime.get(name) != identity
           for name, identity in original.get('native_runtime_sha256', {}).items()):
        raise ValueError('Earlier RAPTOR runtime assets differ; cannot import automatically')
    old_cases = {c['query_id']: (i, c) for i, c in enumerate(read(source / 'inputs.json'), 1)}
    imported = []
    for i, case in enumerate(cases, 1):
        if case['backend'] != 'raptor' or case['query_id'] not in old_cases:
            continue
        old_index, old_case = old_cases[case['query_id']]
        if any(case[k] != v for k, v in old_case.items()):
            raise ValueError('Earlier RAPTOR original inputs differ')
        previous = case_path(source, old_index) / 'diagnostic_results.json'
        target = case_path(output, i) / 'diagnostic_results.json'
        if previous.exists() and not target.exists():
            b2._write_json(target, read(previous))
            if (source / 'usage_attempts.json').exists():
                b2._write_json(target.with_name('usage_attempts.json'), read(source / 'usage_attempts.json'))
            imported.append({'query_id': case['query_id'], 'source': str(previous), 'sha256': sha(previous)})
    if imported:
        b2._write_json(output / 'imported_checkpoints.json', imported)


def freeze_manifest(path, manifest):
    if not path.exists() or read(path) == manifest:
        return freeze(path, manifest)
    old = read(path)
    # Audited recovery of the exact first pilot implementation only. Prompts,
    # source records, models, query transport, budgets and index identities must match.
    expected = {**manifest['implementation_sha256'],
                'live_pilot.py': 'd01cbbd816a16b4de83f3a4c638848a2c874881d91c37cbf53ab4e446850076b',
                'native_pilot_worker.py': '89d4d8fba522a2ee5ec23d96830cdc3e86e818a3d774c36c4bab524b1e5805f8'}
    expected.pop('hippo_snapshot.py')
    if (old.get('implementation_sha256') != expected
            or {k: v for k, v in old.items() if k != 'implementation_sha256'} !=
               {k: v for k, v in manifest.items() if k != 'implementation_sha256'}):
        raise ValueError('Manifest differs beyond the audited HippoRAG mount/retry repair; use a new directory')
    b2._write_json(path.with_name('checkpoint_patch.json'), {
        'reason': 'Private HippoRAG manifest locks; valid empty plans are terminal instead of repeatedly paid.',
        'old_manifest': old, 'replacement_manifest': manifest,
        'completed_probe_answers_rewritten': False})
    b2._write_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path(__file__).with_name('pilot_cases_16.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-questions', type=int, choices=range(1, 17), default=6)
    parser.add_argument('--model', default='openai/gpt-6-luna')
    parser.add_argument('--reasoning-effort', choices=b2.REASONING_EFFORTS, default='low')
    parser.add_argument('--retry-until-complete', action='store_true')
    parser.add_argument('--retry-delay', type=float, default=30)
    parser.add_argument('--max-rounds', type=int, default=0, help='0 means unlimited retry rounds')
    parser.add_argument('--resume-raptor-run', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.retry_delay < 1 or args.max_rounds < 0:
        parser.error('workers >= 1, retry-delay >= 1 and max-rounds >= 0 are required')
    args.output_dir = args.output_dir.resolve()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This pilot output directory already has an active run')
        try:
            cases, provenance = prepare_cases(args.cases, ROOT)
            native_args = argparse.Namespace(native_root=NATIVE, qwen=QWEN, mpnet=MPNET, bge=BGE)
            runtime = {**runtime_manifest(native_args), **extra_runtime_manifest(cases)}
            env = worker_environment(output)
            env['HF_MODULES_CACHE'] = str(output / '.cache/huggingface/modules')
            manifest = {'mode': 'live_native_rag', 'max_questions': args.max_questions,
                        'model': args.model, 'reasoning_effort': args.reasoning_effort,
                        'source_sha256': provenance, 'native_runtime': runtime,
                        'cases': [c['query_id'] for c in cases], 'reference_access': False,
                        'implementation_sha256': {name: sha(Path(__file__).with_name(name)) for name in (
                            'live_pilot.py', 'pilot_cases.py', 'native_pilot_worker.py',
                            'openrouter_embeddings.py', 'live_raptor.py', 'dynamic_followup_q.py',
                            'hippo_snapshot.py')}}
            if any(p.name != '.run.lock' for p in output.iterdir()) and not (output / 'manifest.json').exists():
                raise ValueError('Output directory belongs to another run')
            freeze_manifest(output / 'manifest.json', manifest)
            freeze(output / 'inputs.json', cases)
            import_raptor_checkpoints(args.resume_raptor_run, output, cases, args)
            (output / '.gitignore').write_text(
                '.run.lock\n.cache/\n.kernel-cache/\ncases/*/probes/*/assets\n'
                'cases/*/probes/*/hippo-runtime/\ncases/*/probes/*/hippo-source/\n', encoding='utf-8')
            b2._write_json(output / 'execution_settings.json', {
                'workers': args.workers, 'retry_until_complete': args.retry_until_complete,
                'retry_delay': args.retry_delay, 'max_rounds': args.max_rounds})
            collect_results(output, cases)
            print('Selected: ' + ', '.join(f'{c["source_method"]} {c["conversation_number"]} T{c["original_turn"]}'
                                          for c in cases), flush=True)
            if args.dry_run:
                print(f'Prepared {len(cases)} cases; workers={args.workers}; no API calls or GPU inference.')
                return
            options = client_options()
            if options['base_url'].rstrip('/') != 'https://openrouter.ai/api/v1':
                raise ValueError('This pilot requires the OpenRouter endpoint')
            gpu = GPUQueue(stop, args.retry_delay, wait=args.retry_until_complete)
            complete = run_queue(cases, args,
                lambda i, c: run_case(i, c, args, options, env, gpu), stop,
                lambda: collect_results(output, cases))
            if not complete:
                raise SystemExit('Unfinished cases remain; repeat the same command to resume.')
            print(f'All selected cases completed. Open {output / "viewer.html"}')
        except KeyboardInterrupt:
            stop.set()
            print('Stopped; completed probes and accepted pending questions are retained.', flush=True)
            raise SystemExit(130)
        except (ValueError, OSError, FatalRunError) as error:
            stop.set()
            parser.error(str(error))


if __name__ == '__main__':
    main()
