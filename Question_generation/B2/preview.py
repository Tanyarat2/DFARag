"""Preview the first reviewed B2 question per case, without calling a RAG backend."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from .dynamic_followup_q import (CATEGORIES, DiagnosticDraftExhausted,
                                 DiagnosticModelRunner, PROMPT_TEMPLATE,
                                 REVIEWER_PROMPT, _archive_results, generate_next_question)
from .json_io import write_json as _write_json
from .api_client import client_options
from .inputs import load_cases
from .model_defaults import DEFAULT_MODEL, REASONING_EFFORTS


def preview_cases(cases, runner, output_dir, *, saved_records=None):
    """Use the production planner/reviewer; never manufacture diagnostic answers."""
    by_id = {record['query_id']: record for record in saved_records or []}
    output_dir = Path(output_dir)
    def save():
        records = [by_id[case['query_id']] for case in cases if case['query_id'] in by_id]
        _write_json(output_dir / 'preview_results.json', records)
        return records
    for case in cases:
        existing = by_id.get(case['query_id'])
        if existing is not None and existing['status'] != 'error':
            print(f"{case['query_id']}: reusing {existing['status']}", flush=True)
            continue
        decisions = []
        record = {**case, 'review_decisions': decisions, 'first_question_only': True}
        try:
            questions = generate_next_question(
                case['conversation_history'], case['question'], case['original_rag_answer'],
                [], runner.generate_text, review_question=runner.review_question,
                review_decisions=decisions,
                original_context=case.get('generation_context'),
                context_provenance=case.get('context_provenance'))
            record['questions'] = questions
            record['status'] = ('question_proposed' if any(questions[c] for c in CATEGORIES)
                                else 'no_question_proposed')
        except DiagnosticDraftExhausted:
            record['questions'] = {category: [] for category in CATEGORIES}
            record['status'] = 'draft_retries_exhausted'
        except Exception as exc:
            record.update(status='error', error_type=type(exc).__name__)
            by_id[case['query_id']] = record
            save()
            raise
        by_id[case['query_id']] = record
        save()
        print(f"{case['query_id']}: {record['status']}", flush=True)
        for category in CATEGORIES:
            for question in record['questions'][category]:
                print(f'  {category}: {question}', flush=True)
    return save()


def retry_records(output_dir, cases, summary):
    """Validate a retry before archiving results or calling the models."""
    results_path = output_dir / 'preview_results.json'
    records = json.loads(results_path.read_text(encoding='utf-8'))
    previous_summary = json.loads((output_dir / 'summary.json').read_text(encoding='utf-8'))
    for field in ('question_model', 'review_model', 'model_settings',
                  'planner_prompt_sha256', 'reviewer_prompt_sha256'):
        if previous_summary.get(field) != summary[field]:
            raise ValueError('Saved preview configuration differs; choose a new --output-dir.')
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError('Saved preview records are invalid; choose a new --output-dir.')
    case_map = {case['query_id']: case for case in cases}
    if len({record.get('query_id') for record in records}) != len(records):
        raise ValueError('Saved preview records contain duplicate IDs.')
    for record in records:
        case = case_map.get(record.get('query_id'))
        if case is None or any(record.get(field) != value for field, value in case.items()):
            raise ValueError('Saved preview cases differ; choose a new --output-dir.')
        if record.get('status') not in {'error', 'question_proposed', 'no_question_proposed', 'draft_retries_exhausted'}:
            raise ValueError('Saved preview status is invalid; choose a new --output-dir.')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='Failure_data JSON, annotation JSONL, or prepared B2 JSON')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--model', default=os.environ.get('DYNAMIC_QUESTION_MODEL', DEFAULT_MODEL))
    parser.add_argument('--review-model', default=os.environ.get('DYNAMIC_REVIEW_MODEL'),
                        help='Defaults to the question model when not specified')
    parser.add_argument('--reasoning-effort', choices=REASONING_EFFORTS,
                        default=os.environ.get('DYNAMIC_REASONING_EFFORT'),
                        help='Luna defaults to low; use none for a no-reasoning comparison')
    parser.add_argument('--dry-run', action='store_true',
                        help='Save projected inputs only; no API key, model calls, or RAG required')
    parser.add_argument('--retry-errors', action='store_true',
                        help='Retry failed/unprocessed cases with matching settings; retain successful results')
    args = parser.parse_args()
    cases = load_cases(args.input, args.limit)
    inputs_path = args.output_dir / 'inputs.json'
    has_results = (args.output_dir / 'preview_results.json').exists()
    if has_results and not args.retry_errors:
        parser.error('Preview results already exist; use --retry-errors for failures or choose a new --output-dir')
    if inputs_path.exists() and json.loads(inputs_path.read_text(encoding='utf-8')) != cases:
        parser.error('Saved preview inputs differ; choose a new --output-dir')
    _write_json(inputs_path, cases)
    if args.dry_run:
        print(f'Dry run: {len(cases)} projected cases saved to {inputs_path}; no model or RAG calls.')
        return
    try:
        options = client_options()
    except ValueError as exc:
        parser.error(str(exc))
    from openai import OpenAI
    reviewer_model = args.review_model or args.model
    summary = {'mode': 'first_question_preview', 'adaptive_loop_tested': False,
               'rag_calls': 0, 'human_failure_labels_or_gold_in_inputs': False,
               'input_evidence_policy': 'Original question, answer, history and selected generator context; no gold, human failure labels or later retrieval experiments.',
               'context_coverage': {
                   'available': sum(case.get('generation_context') is not None for case in cases),
                   'unavailable': sum(case.get('generation_context') is None for case in cases),
                   'recorded_empty': sum(case.get('generation_context') == [] for case in cases)},
               'question_model': args.model, 'review_model': reviewer_model,
               'api_endpoint_host': urlsplit(options['base_url']).hostname,
               'input_source': str(args.input),
               'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
               'planner_prompt_sha256': hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest(),
               'reviewer_prompt_sha256': hashlib.sha256(REVIEWER_PROMPT.encode()).hexdigest()}
    with OpenAI(**options) as client:
        runner = DiagnosticModelRunner(client, args.model, reviewer_model,
                                       reasoning_effort=args.reasoning_effort)
        summary['model_settings'] = runner.model_settings
        saved = None
        if has_results:
            try:
                saved = retry_records(args.output_dir, cases, summary)
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            backup = _archive_results(args.output_dir / 'preview_results.json')
            shutil.copy2(args.output_dir / 'summary.json', backup.parent / 'summary.json')
            summary['previous_run_summary'] = str(backup.parent / 'summary.json')
        try:
            records = (preview_cases(cases, runner, args.output_dir, saved_records=saved)
                       if saved is not None else preview_cases(cases, runner, args.output_dir))
            summary['case_count'] = len(records)
        finally:
            summary['usage'] = runner.usage
            _write_json(args.output_dir / 'summary.json', summary)
    print(f'Open {args.output_dir / "preview_results.json"} to review questions and reviewer decisions.')


if __name__ == '__main__':
    main()
