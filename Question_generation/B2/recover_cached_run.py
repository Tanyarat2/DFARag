"""Restore missing checkpoints by replaying saved replies only; never call an API."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from . import evidence_guided as b2
from .evidence_inputs import load_evidence_cases
from .json_io import write_json as _write_json


class CacheOnlyRunner(b2.EvidenceGuidedRunner):
    def __init__(self, settings, cache):
        super().__init__(None, settings['question_generation']['model'], settings['question_review']['model'],
                         settings['record_answer']['model'], settings['final_attribution']['model'],
                         reasoning_effort=settings['question_generation']['reasoning_effort'])
        if self.model_settings != settings:
            raise ValueError('Saved model/prompt settings differ; cannot safely replay this run')
        self.cache = cache
        self.replay_requests = []

    def _request(self, *args, **kwargs):
        raise RuntimeError('Cache-only recovery prohibits API requests')

    def _text(self, role, prompt, limit=None):
        settings = self.model_settings[role]
        limit = limit or settings['max_completion_tokens']
        requested = b2.fingerprint({'role': role, 'prompt': prompt, 'settings': settings, 'limit': limit})
        variants = [('current_request', prompt)]
        # Earlier answer repairs used the same request/feedback without this
        # added copying guide. Only an exact historic request hash is accepted.
        marker = '\nEXACT-COPY REPAIR CONTRACT:\n'
        if role == 'record_answer' and marker in prompt:
            variants.append(('legacy_answer_repair', prompt.split(marker, 1)[0]))
        for variant, candidate in variants:
            key = b2.fingerprint({'role': role, 'prompt': candidate, 'settings': settings, 'limit': limit})
            if key in self.cache and self.cache[key].get('role') == role:
                self.replay_requests.append({'role': role, 'request_hash': key, 'requested_hash': requested,
                                             'variant': variant})
                return self.cache[key]['raw'], {'request_hash': key, 'cache_hit': True, 'usage': {}}
        raise RuntimeError(f'No exact cached request for {role}; recovery stopped without API calls')


def recover_cached_run(output, source, *, count=3, budget=6, strategy='dynamic', include_saved_experiment=True):
    output, source = Path(output), Path(source)
    cases = load_evidence_cases(source, count, include_saved_experiment=include_saved_experiment)
    surviving = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((output / 'cases').glob('*/record.json'))]
    if not surviving:
        raise ValueError('A surviving checkpoint is required to establish this run\'s model settings')
    settings = surviving[0]['model_settings']
    for record in surviving:
        original = next((c for c in cases if c['query_id'] == record['query_id']), None)
        if original is None or record['model_settings'] != settings or record['input_signature'] != b2.fingerprint(
                {'case': original, 'settings': settings, 'strategy': strategy, 'budget': budget}):
            raise ValueError('Surviving checkpoint does not match the supplied original evidence/settings/budget')
    cache_path = output / 'request_cache.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8'))
    runner = CacheOnlyRunner(settings, cache)
    manifest = b2.run_manifest(source, cases, settings, strategy=strategy, budget=budget,
                               include_saved_experiment=include_saved_experiment)
    if (output / 'manifest.json').exists():
        b2.check_manifest_compatibility(output / 'manifest.json', manifest)
    recovery = output / 'recovery' / ('cache_replay_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    staged = []
    for i, case in enumerate(cases, 1):
        destination = output / 'cases' / f'case_{i:03d}'
        if (destination / 'record.json').exists():
            continue
        if destination.exists():
            raise ValueError(f'Refusing to overwrite incomplete directory: {destination}')
        stage = recovery / f'case_{i:03d}'
        record = b2.run_case(case, runner, stage, strategy=strategy, budget=budget)
        if record['status'] != 'complete':
            raise ValueError('Cache replay did not complete')
        staged.append((stage, destination))
    # Publish only after every missing case successfully replays and validates.
    recovery.mkdir(parents=True, exist_ok=True)
    for name in ('conversations.json', 'diagnostic_results.json', 'qa_results.json', 'summary.json'):
        path = output / name
        if path.exists():
            shutil.copy2(path, recovery / ('previous_' + name))
    for stage, destination in staged:
        shutil.copytree(stage, destination)
    restored_metadata = []
    for name, value in [('inputs.json', cases), ('model_settings.json', settings), ('manifest.json', manifest)]:
        if not (output / name).exists():
            _write_json(output / name, value)
            restored_metadata.append(name)
    _write_json(recovery / 'recovery_audit.json', {
        'source': str(source), 'cache_sha256': hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        'restored_checkpoints': [str(destination.relative_to(output)) for _, destination in staged],
        'metadata_reconstructed_from_validated_checkpoints_and_source': restored_metadata,
        'model_calls': 0, 'requests_replayed': runner.replay_requests,
        'note': 'Reconstructed by exact cached requests and current validators; no human labels or new model replies.'})
    b2.collect_results(output, cases, strategy, budget)
    from .build_viewer import build_report
    return build_report(output, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--conversations', type=int, default=3)
    parser.add_argument('--max-questions', type=int, default=6)
    args = parser.parse_args()
    print(f'Recovered without API calls: {recover_cached_run(args.run_dir, args.input, count=args.conversations, budget=args.max_questions)}')


if __name__ == '__main__':
    main()
