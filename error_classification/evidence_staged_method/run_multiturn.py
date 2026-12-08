"""Prepare MTRAG target cases offline; classification requires explicit --execute."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .data.case_io import ROOT, write_json
from .data.multiturn import load_mtrag_cases, HISTORY_POLICIES
from .taxonomy.labels import TAXONOMY_REVISION
from .validation.validator import VALIDATION_POLICY, reranking_document_metrics
from .evidence.multiturn_reliability import POLICY as RELIABILITY_POLICY
from .api.prompt_budget import PromptBudget, PromptBudgetExceeded


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'dataset/Failure_data')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int, default=10)
    group.add_argument('--all-cases', dest='limit', action='store_const', const=None)
    parser.add_argument('--case-ids', nargs='+')
    parser.add_argument('--case-ids-file', type=Path, help='Explicit prepared case IDs; cannot combine with --case-ids')
    parser.add_argument('--history-evidence', type=Path, help='Offline verified exposure/grounding sidecar')
    parser.add_argument('--reference-tasks', type=Path, nargs='+',
                        help='Opt-in local official mtRAG generation-task JSONL exports for verified prior reference history; no documents or exposure changes')
    parser.add_argument('--answerability-tasks', type=Path, nargs='+',
                        help='Explicit local original mtRAG task exports verifying current-task answerability; no prior references or documents are added')
    parser.add_argument('--history-policy', choices=HISTORY_POLICIES, default='recorded-exposure',
        help='Full dialogue is interpretation context; only verified original exposure supplies generation history')
    parser.add_argument('--execute', action='store_true', help='Explicitly enable model API requests; default is preparation only')
    parser.add_argument('--spend-budget-usd', type=float,
                        help='Declared pilot USD budget. Required for paid OpenRouter runs; checked against key allowance and between fresh requests.')
    parser.add_argument('--max-prompt-tokens', type=int, help='Optional conservative input estimate cap; no evidence truncation')
    parser.add_argument('--context-window-tokens', type=int, help='Explicit input + output + overhead context budget')
    parser.add_argument('--prompt-safety-margin-tokens', type=int, default=1024,
                        help='Additional context overhead allowance; default 1024')
    parser.add_argument('--model', default='gpt-4o-mini')
    parser.add_argument('--max-passes', type=int, choices=(1, 2), default=2)
    parser.add_argument('--max-failures', type=int, choices=range(1, 17), default=16)
    parser.add_argument('--api-base-url')
    parser.add_argument('--api-key-env', default='OPENAI_API_KEY')
    parser.add_argument('--temperature-policy', choices=('send', 'omit'), default='send')
    parser.add_argument('--claim-batch-size', type=int, choices=range(0, 9), default=4,
                        help='Generation claims per batch; 0 retains the monolithic comparison path')
    parser.add_argument('--generation-max-output-tokens', type=int, default=6000)
    parser.add_argument('--coverage-max-output-tokens', type=int, default=4000)
    parser.add_argument('--generation-reasoning-effort', choices=('none', 'low', 'medium', 'high'),
                        help='Explicit generation-only setting; omitted preserves the provider default')
    parser.add_argument('--reuse-cache-from', type=Path,
                        help='Read exact validated request caches from an unchanged previous run into this new output')
    args = parser.parse_args(argv)
    try:
        prompt_budget = PromptBudget(args.max_prompt_tokens, args.context_window_tokens, args.prompt_safety_margin_tokens)
    except ValueError as error:
        parser.error(str(error))
    from .api.spending import dollars, SpendingError, SpendingGuard, check_openrouter_allowance
    if args.spend_budget_usd is not None:
        try:
            dollars(args.spend_budget_usd, positive=True)
        except SpendingError as error:
            parser.error(str(error))
    effective_url = args.api_base_url or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    if args.execute and urlsplit(effective_url).hostname == 'openrouter.ai' and args.spend_budget_usd is None:
        parser.error('Paid OpenRouter execution requires --spend-budget-usd; no model request made')
    if args.output.exists():
        parser.error('Use a new output directory to preserve earlier results')
    if min(args.generation_max_output_tokens, args.coverage_max_output_tokens) < 256:
        parser.error('Generation output budgets must be at least 256 tokens')
    if args.case_ids_file and args.case_ids:
        parser.error('Use only one case-ID selection source')
    selected_ids = json.loads(args.case_ids_file.read_text()) if args.case_ids_file else args.case_ids
    if selected_ids is not None and (not isinstance(selected_ids, list) or not selected_ids or
            any(not isinstance(i, str) for i in selected_ids) or len(set(selected_ids)) != len(selected_ids)):
        parser.error('Case IDs must be a nonempty unique string list')
    sidecar = json.loads(args.history_evidence.read_text()) if args.history_evidence else None
    cases = load_mtrag_cases(args.input, limit=args.limit, case_ids=selected_ids, history_evidence=sidecar,
        history_policy=args.history_policy, reference_tasks=args.reference_tasks, answerability_tasks=args.answerability_tasks)
    if not cases:
        parser.error('No designated target records selected')
    recovery = {}
    if args.reuse_cache_from:
        from .api.multiturn_runner import load_recovery_cache
        recovery = load_recovery_cache(args.reuse_cache_from, cases)
    sources = ([args.input / name for name in ('Vector.json', 'HippoRag.json', 'Raptor.json', 'SelfRAG.json')]
               if args.input.is_dir() else [args.input])
    from .answerability.assessor import ANSWERABILITY_POLICY, RESPONSE_PROMPT_POLICY
    manifest = {
        'answerability_policy': ANSWERABILITY_POLICY, 'e9_response_prompt_policy': RESPONSE_PROMPT_POLICY,
        'answerability_task_sources': [str(p.resolve()) for p in args.answerability_tasks or []],
        'dataset': 'MTRAG Failure_data', 'multiturn': True, 'engine': 'staged', 'method': 'b0',
        'analysis_goal': 'multi_label_failure_detection', 'primary_selection': False,
        'case_ids': [c['case_id'] for c in cases], 'case_count': len(cases),
        'history_evidence_policy': cases[0]['pipeline_metadata']['history_evidence_policy'],
        'history_input_policy': args.history_policy,
        **({'reference_history_recovery_policy': 'mtrag_reference_history_recovery_v1',
            'reference_task_sources': cases[0]['reference_history_recovery']['source_files']}
           if args.reference_tasks else {}),
        'context_preparation_policy': 'mtrag_textual_context_current_evidence_v1',
        'document_prompt_policy': 'mtrag_exact_document_text_pool_v1',
        'history_availability_basis': 'verified_original_execution_or_unknown',
        'rewritten_question_usage': 'Recorded hint for interpretation only; original question and execution inputs preserved',
        'reliability_policy': RELIABILITY_POLICY,
        'history_evidence_source': str(args.history_evidence.resolve()) if args.history_evidence else None,
        'history_evidence_sha256': hashlib.sha256(args.history_evidence.read_bytes()).hexdigest() if args.history_evidence else None,
        'input_sources': [{'path': str(p.resolve()), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
        'taxonomy_revision': TAXONOMY_REVISION, 'validation_policy': VALIDATION_POLICY,
        'execution_evidence': 'retrieved_documents, selected_passages and answer are same-run evidence',
        'inference_performed': False, 'execute_requested': args.execute,
        'logical_model_requests_attempted': 0,
        'model': args.model, 'max_passes': args.max_passes, 'max_failures': 16,
        'requested_max_failures': args.max_failures,
        'spend_budget_usd': args.spend_budget_usd,
        'prompt_budget': prompt_budget.to_dict(),
        'temperature_policy': args.temperature_policy,
        'claim_batch_size': args.claim_batch_size,
        'generation_policy': 'mtrag_batched_generation_v2' if args.claim_batch_size else 'monolithic',
        'generation_max_output_tokens': args.generation_max_output_tokens,
        'coverage_max_output_tokens': args.coverage_max_output_tokens,
        'generation_reasoning_effort': args.generation_reasoning_effort,
        'reuse_cache_from': str(args.reuse_cache_from.resolve()) if args.reuse_cache_from else None,
        'recovery_cache_entries': {key: len(value) for key, value in recovery.items()},
    }
    write_json(args.output / 'classifier_inputs.json', cases)
    if args.reference_tasks:
        write_json(args.output / 'reference_history_recovery.json',
                   {c['case_id']: c['reference_history_recovery'] for c in cases})
    from .reporting.multiturn import policy_diagnostics
    write_json(args.output / 'membership_checks.json', {c['case_id']: {
        'selection_membership': c['pipeline_metadata']['selection_membership'],
        'policy_diagnostics': policy_diagnostics(c),
        'reranking_metrics': reranking_document_metrics(c)} for c in cases})
    write_json(args.output / 'manifest.json', manifest)
    if not args.execute:
        print(f'Prepared {len(cases)} target records offline. No model clients or requests created.')
        return
    # Deliberately lazy: preparation neither imports nor constructs an API client.
    from .api.multiturn_runner import MultiturnRunner, ConfigurationError
    from .pipeline.staged import StagedFailureClassifier
    guard = SpendingGuard(args.spend_budget_usd) if args.spend_budget_usd is not None else None
    if guard is not None:
        try:
            allowance = check_openrouter_allowance(effective_url, os.environ.get(args.api_key_env), args.spend_budget_usd)
            write_json(args.output / 'spending_preflight.json', allowance)
        except SpendingError as error:
            write_json(args.output / 'spending_preflight.json', {'status': 'stopped', 'reason': str(error)})
            raise SystemExit(str(error)) from None
    predictions, errors = {}, {}
    for case in cases:
        qid = case['case_id']
        basename = hashlib.sha256(qid.encode('utf-8')).hexdigest()
        runner = None
        stop = False
        try:
            cache_path = args.output / 'case_caches' / (basename + '.json')
            if qid in recovery:
                write_json(cache_path, recovery[qid])
            runner = MultiturnRunner(args.model, [], [], cache_namespace='mtrag_multiturn_v1',
                cache_path=cache_path, checkpoint_path=args.output / 'request_checkpoints' / (basename + '.jsonl'),
                api_base_url=args.api_base_url, api_key_env=args.api_key_env,
                temperature_policy=args.temperature_policy,
                generation_max_output_tokens=args.generation_max_output_tokens,
                coverage_max_output_tokens=args.coverage_max_output_tokens,
                generation_reasoning_effort=args.generation_reasoning_effort,
                prompt_budget=prompt_budget)
            if guard is not None:
                runner.spending_guard = guard
            result, audit = StagedFailureClassifier(runner, max_passes=args.max_passes,
                max_failures=args.max_failures, multiturn=True,
                multiturn_claim_batch_size=args.claim_batch_size).classify(case)
            predictions[qid] = result
            write_json(args.output / 'audits' / (basename + '.json'), {'case_id': qid, 'audit': audit})
        except Exception as error:
            errors[qid] = {'type': type(error).__name__, 'message': str(error)}
            stop = runner is None or isinstance(error, (ConfigurationError, SpendingError, PromptBudgetExceeded))
        finally:
            if runner is not None:
                write_json(args.output / 'usage' / (basename + '.json'), {'case_id': qid,
                    'api_calls': runner.api_calls, 'cache_hits': runner.cache_hits, 'tokens': runner.usage,
                    'claim_checkpoint_hits': runner.claim_checkpoint_hits,
                    'requests': runner.response_metadata})
                size_checks = getattr(runner, 'prompt_size_checks', [])
                size_checks = size_checks if isinstance(size_checks, list) else []
                write_json(args.output / 'prompt_size_checks' / (basename + '.json'), size_checks)
                document_checks = getattr(runner, 'document_prompt_checks', [])
                write_json(args.output / 'document_prompt_checks' / (basename + '.json'),
                           document_checks if isinstance(document_checks, list) else [])
                manifest['logical_model_requests_attempted'] += sum(
                    bool(check.get('model_request_sent')) for check in size_checks)
                manifest['inference_performed'] = (manifest['logical_model_requests_attempted'] > 0
                    or manifest['inference_performed'] or runner.api_calls > 0)
                write_json(args.output / 'manifest.json', manifest)
                runner.client.close()
            if guard is not None:
                write_json(args.output / 'spending_usage.json', guard.snapshot())
        write_json(args.output / 'predictions_by_query.json', predictions)
        write_json(args.output / 'execution_errors.json', errors)
        if stop:
            break
    if errors:
        raise SystemExit(f'{len(errors)} targets failed; see execution_errors.json')


if __name__ == '__main__':
    main()
