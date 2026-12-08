"""Run the ORIGINAL RAGEC classifier on Dragon Ball single-turn cases, on its own (no other method).

Settings: error_classification/conf/RAGEC.yaml (model, endpoint, key variable/file, case source, budget).
The RAGEC logic itself is error_classification/RAGEC/adapter.py (the paper repo's own classes and prompts).

Output folder:
  <output>/<case_id>/ragec/result.json   full RAGEC record for one case (gold chunks, concepts, stage, 10 replies, calls)
  <output>/predictions.json             {case_id: {"ragec": {primary_failure, detected_failures, stage, votes, ...}}}
  <output>/summary.json                 settings, per-session spending, errors; rewritten after every case

Resumable: run the same command again and cases that already have ragec/result.json are skipped (not paid again).
A budget stop ends the run. Other errors are recorded per case; the run stops after max_consecutive_errors in a row.
Human labels are never read here; score afterwards with comparisons/.../score_comparison.py --run <output>.

Usage (from the project root):
  .venvs/ragchecker-official/bin/python -B -m error_classification.RAGEC.run_ragec \
      --mode dry-run|execute --cases all|ID,ID,... [--budget-usd 3.0] --output FOLDER
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
import yaml
SETTINGS = yaml.safe_load((ROOT / 'error_classification/conf/RAGEC.yaml').read_text())
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

SUMMARY_FIELDS = ('primary_failure', 'detected_failures', 'status', 'suggested_stage', 'votes', 'valid_replies')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    tmp.replace(path)


def load_rows():
    rows = {}
    for line in (ROOT / SETTINGS['case_source']).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row['query_id'])] = row
    return rows


def complete_live(model, url, key):
    """One chat call for the original RAGEC prompts: returns (text, usage)."""
    from openai import OpenAI
    def complete(messages, max_tokens):
        with OpenAI(api_key=key, base_url=url, max_retries=0, timeout=180) as client:
            response = client.chat.completions.create(model=model, messages=messages, max_completion_tokens=max_tokens)
        return response.choices[0].message.content, (response.usage.model_dump() if response.usage else None)
    return complete


def complete_fake(messages, max_tokens):
    """Dry run: replies in the formats the original RAGEC parsers expect. No network."""
    text = messages[-1]['content']
    ids = re.findall(r'\[(\d+_\d+)\]', text)
    if '## Task: Find Relevant Chunks' in text:
        return (f'Relevant Chunks: [{ids[0]}]' if ids else 'Relevant Chunks: []'), {'cost': 0}
    if 'whether the concept given is contained' in text:
        return '\n'.join(f'[{i}] True' for i in dict.fromkeys(ids)), {'cost': 0}
    if 'distinct concepts' in text:
        return 'dry run concept one\ndry run concept two', {'cost': 0}
    names = text.rsplit('Your answer should only contain one of the followings', 1)[-1].lstrip(':, \n')
    return names.split(',')[0].strip(), {'cost': 0}


def load_key(parser):
    name = SETTINGS['api_key_env']
    if not os.environ.get(name):
        key_file = ROOT / SETTINGS['key_file']
        if key_file.is_file():
            from dotenv import dotenv_values
            value = dotenv_values(key_file).get(name)
            if value:
                os.environ[name] = value
    if not os.environ.get(name):
        parser.error(f"{name} not found in the environment or {SETTINGS['key_file']}; no request made")
    return os.environ[name]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('dry-run', 'execute'), default='dry-run')
    parser.add_argument('--cases', required=True, help="'all' for every case in case_source, or comma-separated query IDs.")
    parser.add_argument('--budget-usd', type=float, default=SETTINGS['budget_usd'], help='Cap for THIS session (a resumed run gets its own cap).')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)

    from error_classification.RAGEC.adapter import Caller, classify
    from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance

    rows = load_rows()
    ids = list(rows) if args.cases.strip() == 'all' else [c.strip() for c in args.cases.split(',') if c.strip()]
    unknown = [q for q in ids if q not in rows]
    if unknown:
        parser.error('case ids not in case_source: ' + ', '.join(unknown[:5]))
    execute = args.mode == 'execute'
    model = SETTINGS['model'] if execute else SETTINGS['dry_run_model']

    summary_path, predictions_path = args.output / 'summary.json', args.output / 'predictions.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(
        method='original RAGEC (paper repo code via error_classification/RAGEC/adapter.py)',
        settings=SETTINGS, case_source=SETTINGS['case_source'], human_labels_read=False, sessions=[], errors={})
    if summary_path.exists() and summary.get('mode') not in (None, args.mode):
        parser.error(f"{args.output} holds a {summary['mode']} run; use a new folder for {args.mode}")
    summary['mode'], summary['model'] = args.mode, model
    predictions = json.loads(predictions_path.read_text()) if predictions_path.exists() else {}

    guard, complete = None, complete_fake
    session = dict(started=datetime.now(timezone.utc).isoformat(timespec='seconds'), requested_cases=len(ids))
    if execute:
        key = load_key(parser)
        session['allowance_check'] = check_openrouter_allowance(SETTINGS['api_base_url'], key, args.budget_usd)
        guard = SpendingGuard(args.budget_usd)
        complete = complete_live(model, SETTINGS['api_base_url'], key)
    args.output.mkdir(parents=True, exist_ok=True)
    summary['sessions'].append(session)

    done = skipped = 0
    consecutive = 0
    stop_reason = 'finished'

    def run_all():
        nonlocal done, skipped, consecutive, stop_reason
        for n, q in enumerate(ids, 1):
            result_path = args.output / q / 'ragec/result.json'
            if result_path.exists():
                if q not in predictions:
                    saved = json.loads(result_path.read_text())
                    predictions[q] = {'ragec': {k: saved.get(k) for k in SUMMARY_FIELDS}}
                skipped += 1
                continue
            caller = Caller(complete, guard, model=model)
            try:
                result = classify(copy.deepcopy(rows[q]), caller)
            except Exception as error:
                summary['errors'][q] = f'{type(error).__name__}: {str(error)[:300]}'
                write(args.output / q / 'ragec/error.json', dict(error=summary['errors'][q], calls=caller.log))
                print(f'[{n}/{len(ids)}] {q} ERROR {summary["errors"][q]}', flush=True)
                if type(error).__name__ == 'SpendingError':
                    stop_reason = 'budget_stop'
                    return
                consecutive += 1
                if consecutive >= SETTINGS['max_consecutive_errors']:
                    stop_reason = f'{consecutive}_consecutive_errors'
                    return
                continue
            consecutive = 0
            summary['errors'].pop(q, None)
            write(result_path, dict(result, calls=caller.log))
            predictions[q] = {'ragec': dict({k: result.get(k) for k in SUMMARY_FIELDS}, api_calls=len(caller.log))}
            done += 1
            session.update(classified=done, skipped_already_done=skipped,
                           spending=guard.snapshot() if guard is not None else {'reported_usd': 0})
            write(predictions_path, predictions)
            write(summary_path, summary)
            print(f'[{n}/{len(ids)}] {q} stage={result.get("suggested_stage")} main={result.get("primary_failure")}', flush=True)

    try:
        if execute:
            run_all()
        else:
            blocked = RuntimeError('Dry run: network denied')
            with patch.object(socket.socket, 'connect', side_effect=blocked), \
                 patch.object(socket, 'create_connection', side_effect=blocked):
                run_all()
    except KeyboardInterrupt:
        stop_reason = 'interrupted'
    finally:
        session.update(finished=datetime.now(timezone.utc).isoformat(timespec='seconds'), stop_reason=stop_reason,
                       classified=done, skipped_already_done=skipped,
                       spending=guard.snapshot() if guard is not None else {'reported_usd': 0})
        summary['completed_cases'] = sum((args.output / q / 'ragec/result.json').exists() for q in ids)
        write(predictions_path, predictions)
        write(summary_path, summary)
        print(json.dumps(dict(stop_reason=stop_reason, classified_now=done, already_done=skipped,
                              completed=summary['completed_cases'], of=len(ids), errors=len(summary['errors']),
                              spending=session['spending']), indent=2), flush=True)


if __name__ == '__main__':
    main()
