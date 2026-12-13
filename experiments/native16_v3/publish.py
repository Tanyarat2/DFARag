"""Export only reviewable V3 artifacts and push new completed batches."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from common import ARMS, filehash, read, write

REPOSITORY = Path(__file__).resolve().parents[2]
BRANCH = 'Questin_generation_ps'


def publish(exp, push=False):
    if push:
        approval = exp/'git_publication_approval.json'
        if not approval.is_file() or read(approval).get('approved_by_user') is not True:
            raise PermissionError('Explicit V3 GitHub publication approval is pending; local results are preserved.')
        authorized = read(approval)
        remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=REPOSITORY, text=True).strip()
        if authorized.get('remote') != remote or authorized.get('branch') != BRANCH:
            raise PermissionError('Git destination differs from explicit publication approval')
    result_name = exp.name
    destination = REPOSITORY/'result/question_generation'/result_name
    with (exp/'.publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = [exp/name for name in ('experiment_manifest.json', 'inputs.json', 'selection.json',
            'semantic_taxonomy.json', 'completion.json', 'experiment_progress.json', 'offline_validation.json', 'job_order.json')]
        paths += list((exp/'report').glob('*.json')) + [exp/'report/index.html']
        for folder in (exp/'cases').glob('case_*'):
            paths.append(folder/'classification_result_b0.json')
        for arm in ARMS:
            for folder in (exp/'arms'/arm/'cases').glob('case_*'):
                paths += [folder/name for name in ('intent.json', 'static_plan.json', 'diagnostic_results.json',
                    'fairness_contract.json', 'controlled_replay.json', 'classification_input.json',
                    'condition_packet.json', 'mesec_original_row.json', 'classification_result.json', 'classification_input_b0.json',
                    'classification_result_b0.json', 'model_usage.json')]
        hashes = {}
        for source in paths:
            if not source.is_file() or source.is_symlink():
                continue
            relative = source.relative_to(exp/'report') if source.is_relative_to(exp/'report') else source.relative_to(exp)
            data = source.read_bytes()
            if source.suffix == '.json':
                json.loads(data)
            for name in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY'):
                secret = os.environ.get(name)
                if secret and secret.encode() in data:
                    raise ValueError('Credential in export: '+str(relative))
            target = destination/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix+'.tmp')
            temporary.write_bytes(data)
            temporary.replace(target)
            hashes[str(relative)] = filehash(target)
        write(destination/'snapshot_sha256.json', hashes)
        status = read(destination/'completion.json')['status']
        (destination/'README.md').write_text('# Native16 V3: paired B1/B2 diagnostics\n\nStatus: '+status
            +'\n\nB1 precommits all questions before probe answers; B2 adapts to verified previous observations. '
            +'Both use six workers, at most six answered probes, shared native backends, semantic evidence rules and budget ceilings. '
            +'E1/E3/E11 excluded. E8 is not assigned from reference-document counts. '
            +'Scores compare the same completed aligned pairs. Historical B0 and all V2 results are preserved.\n\n'
            +'Run `START_NATIVE16.bat`, or from the repository root:\n\n```bash\n'
            +'python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/'+result_name
            +' --runs-dir result/question_generation --port 8773 --open-browser'
            +'\n```\n\nOpen http://127.0.0.1:8773/ and select the experiment from Question run. '
            +'All Native16 versions share this one viewer. Start only one server.\n')
        print('EXPORTED V3:', status, 'files=', len(hashes), flush=True)
        if push:
            branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPOSITORY, text=True).strip()
            if branch != BRANCH:
                raise ValueError('Refusing publication from another branch')
            relative = str(destination.relative_to(REPOSITORY))
            subprocess.run(['git', 'add', '--', relative], cwd=REPOSITORY, check=True)
            changed = subprocess.run(['git', 'diff', '--cached', '--quiet', '--', relative], cwd=REPOSITORY).returncode
            if changed == 1:
                subprocess.run(['git', 'commit', '-m', f'Publish V3 {status} B1/B2 diagnostic results', '--', relative], cwd=REPOSITORY, check=True)
            elif changed:
                raise RuntimeError('Could not inspect staged results')
            subprocess.run(['git', 'push', '-u', 'origin', f'HEAD:refs/heads/{BRANCH}'], cwd=REPOSITORY, check=True)
    return destination


def watch(exp, push):
    manifest = read(exp/'experiment_manifest.json')
    run_arms = manifest.get('run_arms') or ARMS
    total = 16 * len(run_arms)
    previous = None
    while True:
        count = sum(len(list((exp/'arms'/arm/'cases').glob('*/classification_result.json')))
                    for arm in run_arms)
        exited = (exp/'screen_exit_code.txt').exists()
        progress = exp/'experiment_progress.json'
        current = (count, progress.stat().st_mtime_ns if progress.exists() else 0, exited)
        if current != previous:
            try:
                publish(exp, push)
                print(f'PUBLISHED {count}/{total} active jobs; runner exited={exited}', flush=True)
                previous = current
                if exited:
                    return
            except Exception as error:
                print('PUBLICATION RETRY:', type(error).__name__, str(error)[:200], flush=True)
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--push', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    watch(args.experiment.resolve(), args.push) if args.watch else publish(args.experiment.resolve(), args.push)
