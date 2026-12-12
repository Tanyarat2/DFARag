"""Adaptive B2 questions via OpenRouter, answered by the existing native RAPTOR."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .api_client import client_options
from . import dynamic_followup_q as b2
from .saved_context import select_conversations


BASE = Path('/disk/sp2026rageval/winny')
WORKSPACE = BASE / 'github_jaist/mtrag_rag'
NATIVE = BASE / 'mtrag-native-history-20261205'
QWEN = WORKSPACE / '.hf-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
MPNET = BASE / 'mtrag-rerun/assets/mpnet'
BGE = BASE / 'DGX_RUN/RAGEval/MTRAG-rerank-20261023/.hf-cache/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'{path.name} differs from this run; use a new output directory')
    b2._write_json(path, value)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def runtime_manifest(args):
    files = [args.native_root / 'scripts/raptor_conversation_rerun.py',
             args.native_root / 'scripts/vector_followup_probes.py',
             args.native_root / 'srcs/generators/native.py',
             args.native_root / 'srcs/rewriters/prompts.py',
             args.native_root / 'srcs/pipelines/rerank_trace.py',
             args.native_root / 'RAG/RAPTOR/raptor/tree_structures.py',
             args.native_root / 'assets/fiqa.pkl',
             args.native_root / 'assets/fiqa.metadata.json',
             args.mpnet / 'sentence_bert_config.json',
             args.qwen / 'config.json', args.bge / 'config.json']
    for path in files:
        if not path.is_file():
            raise ValueError(f'Missing native RAPTOR asset: {path}')
    for module in ('openai', 'torch', 'transformers', 'vllm', 'numpy'):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f'Missing {module}; use the existing .venv-selfrag/bin/python')
    # Identity is checked before paid requests and before resuming cached stages.
    return {str(p): sha(p) for p in files}


def worker_environment(output):
    from importlib.metadata import distribution
    cuda = Path(distribution('nvidia-cuda-nvcc').locate_file('nvidia/cu13')).resolve()
    for relative in ('bin/nvcc', 'include/cuda_runtime.h', 'nvvm/libdevice/libdevice.10.bc'):
        if not (cuda / relative).is_file():
            raise ValueError(f'Missing native CUDA asset: {cuda / relative}')
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(WORKSPACE / '.hf-cache'), TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               CUDA_HOME=str(cuda), CUDA_PATH=str(cuda),
               XDG_CACHE_HOME=str(output / '.cache'),
               VLLM_CACHE_ROOT=str(output / '.cache/vllm'),
               FLASHINFER_WORKSPACE_BASE=str(output / '.kernel-cache'),
               VLLM_USE_FLASHINFER_SAMPLER='0', PATH=str(cuda / 'bin') + os.pathsep + env['PATH'])
    # Local model processes do not need the user's remote model credentials.
    for name in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY', 'OPENAI_BASE_URL'):
        env.pop(name, None)
    return env


def answer_history(case, turns):
    history = list(case['conversation_history'])
    history.extend([{'role': 'user', 'content': case['question']},
                    {'role': 'assistant', 'content': case['original_rag_answer']}])
    for turn in turns:
        history.extend([{'role': 'user', 'content': turn['question']},
                        {'role': 'assistant', 'content': turn['response']}])
    return history


def check_gpu_memory():
    """Fail before paid question planning when the native Qwen allocation cannot fit."""
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    if not device or device == '-1':
        raise ValueError('No CUDA device is visible for native RAPTOR')
    result = subprocess.run([
        'nvidia-smi', f'--id={device}', '--query-gpu=memory.free,memory.total',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    free, total = map(float, result.stdout.strip().split(','))
    required = total * 0.92
    if free < required:
        raise ValueError(f'GPU is busy: {free:.0f} MiB free; native Qwen requires about '
                         f'{required:.0f} MiB. Retry the same command when GPU memory is free.')


def stage_ready(stage, path, task_id):
    try:
        rows = ([read(path)] if stage == 'answer' else
                [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()])
    except (ValueError, OSError):
        return False
    if len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get('task_id') != task_id:
        return False
    row = rows[0]
    if stage == 'rewrite':
        return row.get('status') == 'rewritten' and bool(row.get('retrieval_query'))
    if stage == 'retrieve':
        return (row.get('retrieval_status') == 'retrieved' and bool(row.get('candidates'))
                and bool(row.get('selected_passages')))
    return row.get('status') == 'answered' and bool(row.get('answer'))


class NativeRaptorAnswerer:
    def __init__(self, case, case_dir, args, env):
        self.case, self.case_dir, self.args, self.env = case, case_dir, args, env

    def __call__(self, question):
        record, = read(self.case_dir / 'diagnostic_results.json')
        if record['query_id'] != self.case['query_id']:
            raise ValueError('RAPTOR checkpoint belongs to another case')
        number = len(record['turns']) + 1
        root = self.case_dir / 'probes' / f'probe_{number:03d}'
        root.mkdir(parents=True, exist_ok=True)
        request = {'task_id': f'{self.case["query_id"]}:b2:{number}',
                   'question': question, 'history': answer_history(self.case, record['turns'])}
        freeze(root / 'request.json', request)
        users = [m['content'] for m in request['history'] if m['role'] == 'user'] + [question]
        freeze(root / 'inputs.json', [{'task_id': request['task_id'],
               'conversation_id': self.case['query_id'], 'turn': len(users),
               'domain': 'fiqa', 'user_history': users, 'raw_user_query': question}])
        link = root / 'assets'
        assets = self.args.native_root / 'assets'
        if not link.exists():
            link.symlink_to(assets, target_is_directory=True)
        if link.resolve() != assets.resolve():
            raise ValueError('Unexpected RAPTOR asset mount')
        for stage, filename in [('rewrite', 'rewrites.jsonl'),
                                ('retrieve', 'retrieval.jsonl'), ('answer', 'answer.json')]:
            cached = root / filename
            if cached.exists() and stage_ready(stage, cached, request['task_id']):
                continue
            if cached.exists():
                cached.rename(cached.with_name(f'{cached.stem}.failed-{time.time_ns()}{cached.suffix}'))
            check_gpu_memory()
            print(f'    Native RAPTOR {stage}; log: {root / (stage + ".log")}', flush=True)
            command = [sys.executable, '-B', '-m', 'Question_generation.B2.native_raptor_worker',
                       stage, '--probe-dir', str(root), '--native-root', str(self.args.native_root),
                       '--qwen', str(self.args.qwen), '--mpnet', str(self.args.mpnet),
                       '--bge', str(self.args.bge)]
            with (root / (stage + '.log')).open('a', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2],
                                        env=self.env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Native RAPTOR {stage} failed; inspect {root / (stage + ".log")}')
            if not stage_ready(stage, cached, request['task_id']):
                raise RuntimeError(f'Native RAPTOR {stage} did not complete; inspect {cached}')
        rows = [json.loads(line) for line in (root / 'retrieval.jsonl').read_text().splitlines() if line.strip()]
        if len(rows) != 1 or rows[0]['task_id'] != request['task_id']:
            raise ValueError('Unexpected cached RAPTOR retrieval trace')
        trace, answer = rows[0], read(root / 'answer.json')
        if answer['task_id'] != request['task_id'] or answer.get('status') != 'answered' or not answer.get('answer'):
            raise ValueError('RAPTOR did not finish a valid answer')
        return {'answer': answer['answer'], 'answer_mode': 'live_native_raptor',
                'fresh_retrieval': True, 'retrieved_candidates': trace['candidates'],
                'generation_context': [
                    {'chunk_id': p['id'], 'text': p['text']} for p in answer['generation_passages']],
                'pipeline_metadata': {'retrieval_query': trace['retrieval_query'],
                                      'index': trace['index'], 'reranker': trace['reranker'],
                                      'answer_model': answer['answer_model'],
                                      'answer_history': answer['answer_history'],
                                      'generation_attempts': answer['attempts']}}


def collect_results(output, cases, selection):
    records = []
    for i, (case, selected) in enumerate(zip(cases, selection), 1):
        path = output / 'cases' / f'case_{i:03d}' / 'diagnostic_results.json'
        rows = read(path) if path.exists() else [
            {**case, 'rag_answer': case['original_rag_answer'], 'turns': [], 'status': 'prepared'}]
        records.extend({**r, **selected, 'answer_mode': 'live_native_raptor',
                        'fresh_retrieval': True} for r in rows)
    b2._write_json(output / 'diagnostic_results.json', records)
    b2._write_json(output / 'conversations.json', [
        {'conversation_id': cid, 'answer_mode': 'live_native_raptor',
         'failed_turns': [r for r in records if r['conversation_id'] == cid]}
        for cid in dict.fromkeys(r['conversation_id'] for r in records)])
    b2._write_json(output / 'qa_results.json', [
        {'query_id': r['query_id'], 'conversation_id': r['conversation_id'],
         'original_question': r['question'], 'original_answer': r['rag_answer'],
         'status': r['status'], 'fresh_retrieval': True,
         'diagnostic_qa': [{'question': t['question'], 'answer': t['response'],
                            'category': t['category']} for t in r['turns']]}
        for r in records])
    b2._write_json(output / 'summary.json', {
        'mode': 'live_native_raptor', 'fresh_retrieval': True,
        'completed_cases': sum(r['status'] == 'complete' for r in records),
        'completed_probes': sum(len(r['turns']) for r in records),
        'partial_cases': sum(bool(r.get('diagnostics_partial')) for r in records),
        'limitation': 'Later live diagnostic answers do not establish the original failure cause.'})
    from .build_viewer import build_report
    build_report(output, refresh_index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('Failure_data/Raptor.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--conversations', type=int, default=1)
    parser.add_argument('--conversation-id', action='append')
    parser.add_argument('--max-questions', type=int, choices=range(1, 17), default=6)
    parser.add_argument('--model', default='openai/gpt-6-luna')
    parser.add_argument('--reasoning-effort', choices=b2.REASONING_EFFORTS, default='low')
    parser.add_argument('--native-root', type=Path, default=NATIVE)
    parser.add_argument('--qwen', type=Path, default=QWEN)
    parser.add_argument('--mpnet', type=Path, default=MPNET)
    parser.add_argument('--bge', type=Path, default=BGE)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    for key in ('native_root', 'qwen', 'mpnet', 'bge'):
        setattr(args, key, getattr(args, key).resolve())
    output = args.output_dir
    # Serialize runs so simultaneous starts cannot duplicate paid questions.
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This live RAPTOR output directory already has an active run')
        run(args, parser)


def run(args, parser):
    output = args.output_dir
    try:
        cases, selection = select_conversations(args.input, args.conversations, args.conversation_id)
        selected_ids = {s['conversation_id'] for s in selection}
        originals = read(args.input)
        if any(r.get('method', '').lower() != 'raptor' or r.get('domain') != 'fiqa'
               for r in originals if r['id'] in selected_ids):
            raise ValueError('This adapter supports the native FIQA RAPTOR cases only')
        runtime = runtime_manifest(args)
        env = worker_environment(output)
        manifest = {'mode': 'live_native_raptor', 'fresh_retrieval': True,
                    'max_questions': args.max_questions, 'model': args.model,
                    'reasoning_effort': args.reasoning_effort, 'selection': selection,
                    'native_runtime_sha256': runtime,
                    'implementation_sha256': {name: sha(Path(__file__).with_name(name))
                                              for name in ('live_raptor.py', 'native_raptor_worker.py',
                                                           'dynamic_followup_q.py')},
                    'input_sha256': sha(args.input),
                    'history_policy': 'Original history, failed turn, then completed diagnostic Q&A.',
                    'gold_access': 'none'}
        if any(p.name != '.run.lock' for p in output.iterdir()) and not (output / 'manifest.json').exists():
            raise ValueError('Output directory belongs to another run; choose a new output directory')
        freeze(output / 'manifest.json', manifest)
        freeze(output / 'inputs.json', cases)
        (output / '.gitignore').write_text(
            '.run.lock\n.cache/\n.kernel-cache/\ncases/*/probes/*/assets\n', encoding='utf-8')
        if args.dry_run:
            collect_results(output, cases, selection)
            print(f'Prepared {len(cases)} turns for LIVE native RAPTOR, cap {args.max_questions}. '
                  f'No API calls or GPU models loaded. Open {output / "viewer.html"}')
            return
        options = client_options()
        if options['base_url'].rstrip('/') != 'https://openrouter.ai/api/v1':
            raise ValueError('Set OPENAI_BASE_URL=https://openrouter.ai/api/v1 for this OpenRouter pilot')
        check_gpu_memory()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    from openai import OpenAI
    with OpenAI(**options) as client:
        runner = b2.DiagnosticModelRunner(client, args.model, args.model,
            reasoning_effort=args.reasoning_effort, max_questions=args.max_questions)
        freeze(output / 'model_settings.json', runner.model_settings)
        usage_path = output / 'usage_attempts.json'
        usage = read(usage_path) if usage_path.exists() else []
        usage.append(runner.usage)
        runner.on_usage = lambda _: b2._write_json(usage_path, usage)
        try:
            for i, case in enumerate(cases, 1):
                case_dir = output / 'cases' / f'case_{i:03d}'
                print(f'Live RAPTOR case {i}/{len(cases)}: {case["query_id"]}', flush=True)
                answerer = NativeRaptorAnswerer(case, case_dir, args, env)
                try:
                    b2.run_dynamic_method([case], runner.generate_text, answerer, case_dir,
                        generation_model=args.model, review_question=runner.review_question,
                        reviewer_model=args.model, model_settings=runner.model_settings,
                        max_questions=args.max_questions)
                finally:
                    collect_results(output, cases, selection)
        finally:
            b2._write_json(usage_path, usage)
    print(f'Open {output / "viewer.html"}; questions and answers are in qa_results.json')


if __name__ == '__main__':
    main()
