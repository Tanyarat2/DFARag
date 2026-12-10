"""Classify every exported pilot case with MESEC (default) or legacy classifier.

Supports matched B0 (no B2 diagnostics) and B2 (verified probes + 3-stage ledger)
conditions using the friend's hash-locked MESEC engine via mesec_adapter.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .api_client import client_options
from .json_io import write_json as _write_json
from .mesec_adapter import (
    ADAPTER_POLICY,
    attach_b2_diagnostics,
    classify_with_mesec,
    load_mesec_case,
    predicted_labels,
)
from .model_defaults import DEFAULT_MODEL


def _result_filename(engine: str, condition: str) -> str:
    if engine == 'mesec' and condition == 'b0':
        return 'classification_result_b0.json'
    return 'classification_result.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--engine', choices=('mesec', 'legacy'), default='mesec',
                        help='Classifier backend: friend MESEC multi-turn engine (default) or legacy failure_classification.')
    parser.add_argument('--condition', choices=('b2', 'b0'), default='b2',
                        help='b2 includes B2 probes/ledger (writes classification_result.json); b0 runs matched MESEC baseline (writes classification_result_b0.json).')
    parser.add_argument('--max-passes', type=int, choices=(1, 2), default=2)
    parser.add_argument('--claim-batch-size', type=int, choices=range(0, 9), default=4,
                        help='MESEC generation claim batch size (default 4).')
    parser.add_argument('--temperature-policy', choices=('send', 'omit'), default='send',
                        help='MESEC runner temperature policy (default send).')
    parser.add_argument('--generation-reasoning-effort', choices=('none', 'low', 'medium', 'high'), default=None,
                        help='Optional MESEC generation-only reasoning effort.')
    parser.add_argument('--reuse-b0-from', type=Path, default=None,
                        help='Copy saved classification_result_b0.json files (matched by case_id) from an earlier run so MESEC B0 is not re-run.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--refresh-inputs', action='store_true',
                        help='Re-export original evidence with saved interviews; no question generation.')
    parser.add_argument('--pilot', type=Path)
    args = parser.parse_args()
    if args.engine == 'legacy' and args.condition == 'b0':
        parser.error('--condition b0 is supported with --engine mesec')

    manifest = json.loads((args.output_dir / 'selection.json').read_text(encoding='utf-8'))
    selection = manifest['selection']
    if args.pilot is None:
        args.pilot = Path(manifest['source']) if any(s.get('source_run') for s in selection) else Path('Failure_data')
    if any(s.get('source_run') for s in selection) and args.pilot.name != 'RAG_N':
        parser.error('RAG_N selection requires the matching RAG_N classifier input')
    if args.refresh_inputs:
        from .pilot_turns import classifier_references, export_classifier_case
        references = classifier_references(args.pilot)
        cases = {case['query_id']: case for case in json.loads((args.output_dir / 'inputs.json').read_text(encoding='utf-8'))}
        for index, source in enumerate(selection, 1):
            folder = args.output_dir / 'cases' / f'case_{index:03d}'
            records = json.loads((folder / 'diagnostic_results.json').read_text(encoding='utf-8'))
            record = next(record for record in records if record['query_id'] == source['query_id'])
            ledger_path = folder / 'diagnostic_ledger.json'
            ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else None
            export_classifier_case(folder, cases[source['query_id']], source, record, references[source['query_id']], ledger=ledger)

    paths = [args.output_dir / 'cases' / f'case_{i:03d}' / 'classification_input.json'
             for i in range(1, len(selection) + 1)]
    for path, source in zip(paths, selection):
        if not path.exists():
            parser.error(f'Missing classifier input: {path}')
        case = json.loads(path.read_text(encoding='utf-8'))
        if case['case_id'] != source['query_id']:
            parser.error(f'Wrong case identity: {path}')

    if args.reuse_b0_from is not None:
        src_sel = json.loads((args.reuse_b0_from / 'selection.json').read_text(encoding='utf-8'))['selection']
        src_by_id = {
            item['query_id']: args.reuse_b0_from / 'cases' / f'case_{idx:03d}' / 'classification_result_b0.json'
            for idx, item in enumerate(src_sel, 1)
        }
        reusable = []
        for path, source in zip(paths, selection):
            src_file = src_by_id.get(source['query_id'])
            if src_file and src_file.is_file():
                saved = json.loads(src_file.read_text(encoding='utf-8'))
                native = attach_b2_diagnostics(load_mesec_case(args.pilot, source['query_id']), None, condition='b0')
                hashes = {
                    hashlib.sha256(json.dumps(
                        ['mesec', 'b0', policy, native, args.model, args.max_passes,
                         args.claim_batch_size, args.temperature_policy, args.generation_reasoning_effort],
                        sort_keys=True).encode('utf-8')).hexdigest()
                    for policy in ('mesec_b2_runtime_wrapper_v1', ADAPTER_POLICY)
                }
                if saved.get('engine') != 'mesec' or saved.get('condition') != 'b0' or saved.get('input_sha256') not in hashes:
                    parser.error(f'B0 evidence/model/settings mismatch: {src_file}')
                reusable.append((path.with_name('classification_result_b0.json'), saved))
        for destination, saved in reusable:
            _write_json(destination, saved)
        print(f'Reused {len(reusable)}/{len(selection)} matched MESEC B0 results from {args.reuse_b0_from}')

    if args.engine == 'mesec':
        mesec_cases = [load_mesec_case(args.pilot, source['query_id']) for source in selection]
        if args.dry_run:
            print(f'Validated {len(paths)} MESEC ({args.condition}) inputs. Every selected case will be assessed.')
            return
        from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner

        options = client_options()
        api_key_env = 'OPENROUTER_API_KEY' if os.environ.get('OPENROUTER_API_KEY', '').strip() else 'OPENAI_API_KEY'
        result_name = _result_filename('mesec', args.condition)
        cache_dir = args.output_dir / f'mesec_{args.condition}_caches'
        checkpoint_dir = args.output_dir / f'mesec_{args.condition}_checkpoints'

        for path, mesec_case in zip(paths, mesec_cases):
            saved_input = json.loads(path.read_text(encoding='utf-8'))
            prepared = attach_b2_diagnostics(mesec_case, saved_input, condition=args.condition)
            identity = hashlib.sha256(json.dumps(
                ['mesec', args.condition, ADAPTER_POLICY, prepared, args.model,
                 args.max_passes, args.claim_batch_size, args.temperature_policy,
                 args.generation_reasoning_effort], sort_keys=True).encode('utf-8')).hexdigest()
            result_path = path.with_name(result_name)
            if result_path.exists():
                saved = json.loads(result_path.read_text(encoding='utf-8'))
                if saved.get('input_sha256') == identity:
                    print(f'Reusing MESEC ({args.condition}) {mesec_case["case_id"]} -> {sorted(predicted_labels(saved["prediction"]))}')
                    continue
            basename = hashlib.sha256(mesec_case['case_id'].encode('utf-8')).hexdigest()
            runner = MultiturnRunner(
                args.model, [], [],
                cache_namespace=f'mesec_{args.condition}_v1',
                cache_path=cache_dir / f'{basename}.json',
                checkpoint_path=checkpoint_dir / f'{basename}.jsonl',
                api_base_url=options['base_url'],
                api_key_env=api_key_env,
                temperature_policy=args.temperature_policy,
                generation_reasoning_effort=args.generation_reasoning_effort,
            )
            try:
                prediction, audit = classify_with_mesec(
                    mesec_case, runner,
                    condition=args.condition,
                    saved_case_input=saved_input,
                    max_passes=args.max_passes,
                    claim_batch_size=args.claim_batch_size,
                )
            finally:
                runner.client.close()
            _write_json(result_path, {
                'input_sha256': identity,
                'engine': 'mesec',
                'condition': args.condition,
                'model': args.model,
                'case_id': mesec_case['case_id'],
                'base_input_sha256': hashlib.sha256(json.dumps(mesec_case, sort_keys=True).encode()).hexdigest(),
                'classification_input_sha256': hashlib.sha256(json.dumps(saved_input, sort_keys=True).encode()).hexdigest(),
                'experiment_settings': {
                    'adapter_policy': ADAPTER_POLICY, 'model': args.model,
                    'max_passes': args.max_passes, 'claim_batch_size': args.claim_batch_size,
                    'temperature_policy': args.temperature_policy,
                    'generation_reasoning_effort': args.generation_reasoning_effort},
                'prediction': prediction,
                'audit': audit,
            })
            print(f'Classified MESEC ({args.condition}) {mesec_case["case_id"]} -> {sorted(predicted_labels(prediction))}')
        return

    if args.dry_run:
        print(f'Validated {len(paths)} legacy classifier inputs. Every selected case will be assessed.')
        return
    from failure_classification.errorclassification.api.client import ClassifierRunner
    from failure_classification.errorclassification.pipeline.classifier import FailureClassifier
    options = client_options()
    runner = ClassifierRunner(
        args.model, {}, {}, api_base_url=options['base_url'],
        api_key_env='OPENROUTER_API_KEY' if os.environ.get('OPENROUTER_API_KEY', '').strip() else 'OPENAI_API_KEY',
        cache_path=args.output_dir / 'classifier_request_cache.json')
    classifier = FailureClassifier(runner, method='b2', max_passes=args.max_passes, max_failures=16)
    for path in paths:
        case = json.loads(path.read_text(encoding='utf-8'))
        identity = hashlib.sha256(json.dumps(
            [case, args.model, args.max_passes], sort_keys=True).encode()).hexdigest()
        result_path = path.with_name('classification_result.json')
        if result_path.exists():
            saved = json.loads(result_path.read_text(encoding='utf-8'))
            if saved.get('input_sha256') == identity:
                print(f'Reusing {case["case_id"]}')
                continue
        prediction, audit = classifier.classify(case)
        _write_json(result_path, {'input_sha256': identity, 'engine': 'legacy', 'condition': 'b2',
                                  'model': args.model, 'prediction': prediction, 'audit': audit})
        print(f'Classified {case["case_id"]}')


if __name__ == '__main__':
    main()
