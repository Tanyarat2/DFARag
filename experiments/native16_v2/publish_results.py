"""Export an allowlisted result snapshot; optionally commit and push this branch."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
RESULT_NAME = 'native16_v2_min1_20261212'


def command(*args):
    return subprocess.run(args, cwd=REPOSITORY, check=True)


@contextmanager
def publication_lock(experiment):
    # Serialize the final runner publication and the incremental publisher.
    import fcntl
    with (experiment / '.publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(experiment, push=False):
    experiment = experiment.resolve()
    with publication_lock(experiment):
        return export_snapshot(experiment, push)


def export_snapshot(experiment, push=False):
    experiment = experiment.resolve()
    if push:
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPOSITORY, text=True).strip()
        if branch != 'experiment/native16-v2-min-one':
            raise ValueError('Refusing publication from an unexpected branch: ' + branch)
    destination = REPOSITORY / 'result/question_generation' / RESULT_NAME
    destination.mkdir(parents=True, exist_ok=True)
    # Never export request caches, credentials, model assets or process logs.
    paths = [experiment / name for name in (
        'experiment_manifest.json', 'corpus_manifest.json',
        'offline_validation.json', 'runtime_changes.json')]
    paths += [experiment / 'run' / name for name in (
        'inputs.json', 'selection.json', 'summary.json', 'qa_results.json',
        'diagnostic_results.json', 'conversations.json', 'gold_metrics.json',
        'gold_metrics.md', 'experiment_progress.json', 'classification_progress.json',
        'completion.json', 'usage_attempts.json', 'viewer.html')]
    if not (experiment / 'run/completion.json').exists():
        paths.append(experiment / 'completion.json')
    for folder in sorted((experiment / 'run/cases').glob('case_*')):
        paths += [folder / name for name in (
            'classification_result.json', 'classification_result_b0.json',
            'classification_input.json', 'classification_input_b0.json',
            'diagnostic_results.json', 'document_identity_proof.json')]
    hashes = {}
    for source in paths:
        if not source.is_file() or source.is_symlink():
            continue
        relative = source.relative_to(experiment / 'run') if source.is_relative_to(experiment / 'run') else Path(source.name)
        data = source.read_bytes()
        if source.suffix == '.json':
            json.loads(data)
        for name in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY'):
            secret = os.environ.get(name, '')
            if secret and secret.encode() in data:
                raise ValueError('Credential in export: ' + str(relative))
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + '.tmp')
        temporary.write_bytes(data)
        temporary.replace(target)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    status = json.loads((destination / 'completion.json').read_text())
    exit_path = experiment / 'screen_exit_code.txt'
    if exit_path.is_file():
        runner_exit = int(exit_path.read_text().strip())
        status['runner_exit_code'] = runner_exit
        if runner_exit and status['status'] in ('running', 'prepared_not_run'):
            status.update(status='incomplete', complete=False)
        data = (json.dumps(status, indent=2) + '\n').encode()
        (destination / 'completion.json').write_bytes(data)
        hashes['completion.json'] = hashlib.sha256(data).hexdigest()
    # The runner refreshes aggregates when a whole turn finishes. Rebuild the
    # exported summary from the copied checkpoints so early probes are visible.
    records = []
    for path in sorted((destination / 'cases').glob('*/diagnostic_results.json')):
        records.extend(json.loads(path.read_text()))
    summary = {'version': 'native16-v2', 'status': status['status'],
        'selected_cases': 16,
        'completed_cases': sum(r.get('status') == 'complete' for r in records),
        'completed_probes': sum(len(r.get('turns', [])) for r in records),
        'cases_with_answers': sum(bool(r.get('turns')) for r in records),
        'workers': 4, 'minimum_answered_questions': 1, 'maximum_questions': 6}
    data = (json.dumps(summary, ensure_ascii=False, indent=2) + '\n').encode()
    (destination / 'summary.json').write_bytes(data)
    hashes['summary.json'] = hashlib.sha256(data).hexdigest()
    (destination / 'snapshot_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    (destination / 'README.md').write_text(
        '# Native16 V2 results\n\n'
        f'Status: **{status["status"]}**. See `experiment_progress.json` and `gold_metrics.json` for coverage.\n\n'
        'Minimum one reviewed, answered probe; maximum six. Four workers share an exclusive GPU queue. '
        'B0 and human Gold are frozen from V1. Partial scores cover completed pairs only; '
        'the main comparison excludes the existing case 15 answer-variant mismatch.\n\n'
        'Open from the repository root:\n\n'
        '```bash\npython -B -m Question_generation.B2.interview_server '
        f'--output-dir result/question_generation/{RESULT_NAME} '
        '--runs-dir result/question_generation --port 8773\n```\n\n'
        'Then visit http://127.0.0.1:8773/ . On Windows, use `START_NATIVE16_V2.bat`.\n\n'
        'The snapshot excludes API caches, secrets, logs and model assets. '
        'The full experiment and paid caches remain on the experiment server.\n')
    print(f'Exported {len(hashes)} files: {destination}; status={status["status"]}', flush=True)
    if push:
        relative = str(destination.relative_to(REPOSITORY))
        command('git', 'add', '--', relative)
        changed = subprocess.run(['git', 'diff', '--cached', '--quiet', '--', relative], cwd=REPOSITORY).returncode
        if changed == 1:
            command('git', 'commit', '-m', f'Publish native16 V2 {status["status"]} results', '--', relative)
        elif changed != 0:
            raise RuntimeError('Could not inspect staged result changes')
        command('git', 'push', '-u', 'origin', 'HEAD:refs/heads/experiment/native16-v2-min-one')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--push', action='store_true')
    args = parser.parse_args()
    publish(args.experiment, args.push)
