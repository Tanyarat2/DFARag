"""Run a small live classification pilot without requiring a matching baseline run."""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from dotenv import dotenv_values
from error_classification.evidence_staged_method.data.case_io import ROOT, build_case_input, write_json
from error_classification.evidence_staged_method.pipeline.classifier import FailureClassifier
from error_classification.evidence_staged_method.pipeline.staged import StagedFailureClassifier
from error_classification.evidence_staged_method.api.client import ClassifierRunner
from error_classification.evidence_staged_method.api.prompt_budget import PromptBudget, PromptBudgetExceeded
from error_classification.evidence_staged_method.data.models import Conversation, ConversationTurn
from error_classification.evidence_staged_method.prompts.constructor import EVIDENCE_FIRST_PROMPT
from error_classification.evidence_staged_method.validation.validator import gold_document_coverage, reranking_document_metrics, VALIDATION_POLICY
from error_classification.evidence_staged_method.taxonomy.labels import TAXONOMY_REVISION
from error_classification.evidence_staged_method.configuration.config import DEFAULT_CONFIG, load_settings
from error_classification.evidence_staged_method.reporting.report import render_failure_explanations


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML settings file')
    parser.add_argument('--input', dest='input_file', type=Path)
    parser.add_argument('--output', dest='output_dir', type=Path)
    parser.add_argument('--model', dest='model_name')
    parser.add_argument('--engine', choices=['legacy', 'staged'])
    parser.add_argument('--e10-conversion-guard', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Opt in to explicit E10 fabrication evidence and scoped context-limitation checks')
    parser.add_argument('--unanswerable-shortcut', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Verified-unanswerable request answered substantively: E9 main by rule; skip chunking and E5/E6 checks')
    parser.add_argument('--compact-primary-prompt', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Main-failure prompt without repeated chunk text (citations still checked against full text)')
    parser.add_argument('--compact-generation-prompt', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Generation prompt sends each top-5 chunk once, as passages (single-turn path)')
    parser.add_argument('--chunking-anchor-rule', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Deterministic E1 rule: missed answer chunks that lost the question entity; E1 main by rule (no chunking AI call)')
    parser.add_argument('--e7-document-rule', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='E7 main by rule whenever the E7 document count holds (single-turn)')
    parser.add_argument('--c11-retrieval', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Opt in to C11 E5/E6 proof validation; preserves the configured primary selector')
    parser.add_argument('--e5-e6-semantics', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help='Opt in to isolated E5/E6 relevance-versus-coverage reasoning')
    parser.add_argument('--preserve-trace-evidence',action=argparse.BooleanOptionalAction,default=argparse.SUPPRESS,
        help='Opt in to trace normalization preserving raw uncertainty and evidence sets')
    parser.add_argument('--simple-e10-e13',action=argparse.BooleanOptionalAction,default=argparse.SUPPRESS,
        help='Opt in to isolated answer-first E10/E13 experiment (adds two focused stages)')
    parser.add_argument('--generation-phase2',action=argparse.BooleanOptionalAction,default=argparse.SUPPRESS,
        help='Opt in to experimental Phase 2 generation coverage and mechanism checks')
    parser.add_argument('--verify-claims', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help='Opt in to experimental independent assertion verification (staged only)')
    parser.add_argument('--official-ragchecker',action=argparse.BooleanOptionalAction,default=argparse.SUPPRESS,
                        help='Use installed official RAGChecker extraction/checking/metrics (staged only)')
    parser.add_argument('--max-failures', type=int)
    parser.add_argument('--max-passes', type=int)
    parser.add_argument('--method', choices=['b0', 'b1', 'b2'])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int)
    group.add_argument('--all-cases', dest='limit', action='store_const', const=None)
    parser.add_argument('--case-ids', dest='case_ids', nargs='+')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--reuse-cache-from', dest='reuse_cache_from', type=Path)
    parser.add_argument('--api-base-url')
    parser.add_argument('--api-key-env')
    parser.add_argument('--token-limit-parameter', choices=['max_completion_tokens', 'max_tokens'])
    parser.add_argument('--temperature-policy', choices=['send','omit'], help='Omit for models that only accept their default temperature')
    parser.add_argument('--max-prompt-tokens', type=int, help='Optional conservative input estimate cap; never truncates evidence')
    parser.add_argument('--context-window-tokens', type=int, help='Explicit total context budget; includes actual reserved output')
    parser.add_argument('--prompt-safety-margin-tokens', type=int, help='Additional context overhead allowance; default 1024')
    options = vars(parser.parse_args())
    config_path = options.pop('config')
    try:
        settings = load_settings(config_path, overrides=options)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args = argparse.Namespace(**settings.to_dict())
    args.input, args.output, args.model = settings.input_file, settings.output_dir, settings.model_name
    args.reuse_cache_from = settings.reuse_cache_from
    prompt_budget = PromptBudget(args.max_prompt_tokens, args.context_window_tokens, args.prompt_safety_margin_tokens)
    for key, value in dotenv_values(ROOT / '.envrc').items():
        if value and key not in os.environ:
            os.environ[key] = value
    out = args.output
    if out.exists():
        raise ValueError('Use a new output directory to preserve earlier results')
    raw = args.input.read_text(encoding='utf-8')
    rows = json.loads(raw) if args.input.suffix == '.json' else [json.loads(line) for line in raw.splitlines() if line.strip()]
    if args.case_ids:
        rows = [row for row in rows if str(row.get('query_id', row.get('case_id'))) in args.case_ids]
    rows = rows[:args.limit]
    cases = [build_case_input(row) for row in rows]
    write_json(out / 'classifier_inputs.json', cases)
    from .answerability.assessor import ANSWERABILITY_POLICY, LEGACY_ANSWERABILITY_POLICY, RESPONSE_PROMPT_POLICY
    write_json(out / 'manifest.json', {'model': args.model, 'engine':args.engine, 'limit': args.limit,
        'answerability_policies': {'MTRAG': ANSWERABILITY_POLICY, 'legacy_singleturn': LEGACY_ANSWERABILITY_POLICY},
        'mtrag_e9_response_prompt_policy': RESPONSE_PROMPT_POLICY,
        'max_passes': args.max_passes, 'max_failures': args.max_failures, 'method': args.method,
        'config_file': str(config_path.resolve()), 'settings': settings.to_dict(), 'input_file': str(args.input.resolve()), 'taxonomy_revision': TAXONOMY_REVISION,
        'validation_policy': VALIDATION_POLICY, 'started_at': datetime.now().isoformat(),
        'note': 'Independent single-turn cases; saved reconstructed evidence, not confirmed historical logs.'})
    write_json(out / 'resolved_config.json', {'error_classification': settings.to_dict()})
    (out / 'classification_prompt.txt').write_text(EVIDENCE_FIRST_PROMPT)
    if args.reuse_cache_from:
        (out / 'case_caches').mkdir(exist_ok=True)
        for case in cases:
            cached = args.reuse_cache_from / 'case_caches' / f'{case["case_id"]}.json'
            if cached.exists():
                shutil.copy2(cached, out / 'case_caches' / cached.name)
    source_root = Path(__file__).resolve().parent
    for source in source_root.rglob('*.py'):
        snapshot = out / 'source_snapshot' / source.relative_to(source_root)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    def one(case):
        qid = case['case_id']
        runner = ClassifierRunner(args.model, [], [], cache_namespace='independent_generation_pilot_v9',
            cache_path=out / 'case_caches' / f'{qid}.json',
            api_base_url=args.api_base_url, api_key_env=args.api_key_env,
            token_limit_parameter=args.token_limit_parameter, temperature_policy=args.temperature_policy,
            prompt_budget=prompt_budget)
        try:
            turn = ConversationTurn.from_case_input(case)
            classifier_type = StagedFailureClassifier if args.engine == 'staged' else FailureClassifier
            result, audit = classifier_type(runner, max_passes=args.max_passes, max_failures=args.max_failures,
                method=args.method, **({'verify_claims':args.verify_claims,'official_ragchecker':args.official_ragchecker,
                    'generation_phase2':args.generation_phase2,'simple_e10_e13':args.simple_e10_e13,'preserve_trace_evidence':args.preserve_trace_evidence,
                    'e5_e6_semantics':args.e5_e6_semantics,'c11_retrieval':args.c11_retrieval,
                    **({'e10_conversion_guard':True} if args.e10_conversion_guard else {}),
                    **({'unanswerable_shortcut':True} if args.unanswerable_shortcut else {}),
                    **({'compact_primary_prompt':True} if args.compact_primary_prompt else {}),
                    **({'compact_generation_prompt':True} if args.compact_generation_prompt else {}),
                    **({'chunking_anchor_rule':True} if args.chunking_anchor_rule else {}),
                    **({'e7_document_rule':True} if args.e7_document_rule else {})}
                    if args.engine=='staged' else {})).classify(turn)
            write_json(out / 'audits' / f'{qid}.json', audit)
            write_json(out / 'failures' / f'{qid}.json', result)
            return qid, result, Conversation(str(qid), [turn]).to_dict(), {
                'api_calls': runner.api_calls, 'cache_hits': runner.cache_hits, 'tokens': runner.usage,
                'answerability_requests': result.get('answerability_requests'),
                'total_model_requests': result.get('total_model_requests')}
        finally:
            size_checks = getattr(runner, 'prompt_size_checks', [])
            write_json(out / 'prompt_size_checks' / f'{qid}.json', size_checks if isinstance(size_checks, list) else [])
            runner.client.close()
    predictions, conversations, usage, errors = {}, {}, {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, c): c['case_id'] for c in cases}
        for future in as_completed(futures):
            qid = futures[future]
            try:
                qid, result, conversation, counts = future.result()
                predictions[qid], conversations[qid], usage[qid] = result, conversation, counts
                print(f'{len(predictions)}/{len(cases)} case {qid}: {result["supported_failures"]}; primary={result["primary_failure"]}', flush=True)
            except Exception as error:
                errors[qid] = type(error).__name__
                detail = ': ' + str(error) if isinstance(error, PromptBudgetExceeded) else ''
                print(f'Case {qid} failed: {type(error).__name__}{detail}', flush=True)
            write_json(out / 'predictions_by_query.json', predictions)
            write_json(out / 'conversations.json', [conversations[c['case_id']] for c in cases if c['case_id'] in conversations])
            write_json(out / 'usage.json', usage)
            write_json(out / 'execution_errors.json', errors)
    checks = {}
    lines = ['# Classification run', '',
        f'Model: {args.model}. Completed: {len(predictions)}/{len(cases)}. Saved reconstructed traces.', '',
        '| Case | Gold doc recall | Gold docs lost | Gold docs in top 3 | Computed pipeline flags | Accepted semantic proposals |',
        '|---|---|---|---|---|---|']
    for case in cases:
        qid = case['case_id']
        coverage, metrics = gold_document_coverage(case), reranking_document_metrics(case)
        result = predictions.get(qid, {})
        retrieval = result.get('retrieval_evidence_assessment') or {}
        expected = {'E4': {'failure': True, 'pass': False}.get(retrieval.get('e4_status')),
                    'E7': metrics['e7_failure'], 'E8': metrics['e8_failure']}
        result = predictions.get(qid, {})
        accepted = result.get('supported_failures', [])
        checks[qid] = {'coverage': coverage, 'answer_evidence': retrieval, 'reranking': metrics, 'threshold_flags': expected,
                       'accepted_labels': accepted, 'emitted_pipeline_failures': result.get('pipeline_failures', []),
                       'generation_review': result.get('generation_review'),
                       'unemitted_threshold_failures': [k for k,v in expected.items() if v and k not in result.get('pipeline_failures', [])],
                       'accepted_threshold_conflicts': [k for k,v in expected.items() if v is not True and k in accepted]}
        flags = ', '.join(k for k,v in expected.items() if v) or 'none'
        loss = f'{len(metrics["lost_gold_document_ids"])}/{len(metrics["retrieved_gold_document_ids"])}'
        lines.append(f'| {qid} | {coverage["recall"]} | {loss} | {len(metrics["top_k_gold_document_ids"])} | {flags} | {", ".join(accepted) or "none"} |')
    lines += ['', 'E4 follows the separately assessed essential answer evidence. E7/E8 use document thresholds; document recall alone never determines E4.',
              'Generation review status:']
    for qid, result in predictions.items():
        lines.append(f'- {qid}: {result.get("generation_review", {}).get("status", "unknown")}; '
                     f'answerability={str((result.get("generation_assessment") or {}).get("answerability", "unknown"))}; '
                     f'primary={result.get("primary_failure")}.')
    write_json(out / 'threshold_checks.json', checks)
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    (out / 'failure_explanations.md').write_text(render_failure_explanations(predictions))
    if errors:
        raise SystemExit(f'{len(errors)} cases failed; see execution_errors.json')


if __name__ == '__main__':
    main()
