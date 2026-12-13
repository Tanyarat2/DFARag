"""Run the existing MESEC and finalizer for matched B0/B1/B2 saved interviews."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('b0', 'b1', 'b2')
POLICY = 'native16_matched_mesec_v1'
ADOPTED_CORE = 'esec_engine_v2'
_MESEC_INSTALL_LOCK = threading.Lock()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, value):
    from .json_io import write_json
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def engine_identity():
    """Verify locked source content; record Windows line endings separately."""
    lock = read(ROOT/'error_classification/conf/esec_engine_lock.json')[ADOPTED_CORE]
    canonical, raw = {}, {}
    for name, expected in lock['files'].items():
        if not name.startswith('error_classification/evidence_staged_method/'):
            continue
        data = (ROOT/name).read_bytes()
        actual = hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()
        if actual != expected:
            raise ValueError('MESEC frozen engine differs from its lock: '+name)
        canonical[name], raw[name] = actual, hashlib.sha256(data).hexdigest()
    for path in sorted((ROOT/'error_classification/ESEC/multi_turn').glob('*.py')):
        canonical[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    for name in ('condition_advisory.py', 'condition_evidence.py'):
        path = Path(__file__).with_name(name)
        canonical[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return {'lock_version': ADOPTED_CORE, 'source_sha256': canonical, 'raw_core_sha256': raw,
            'canonical_source_fingerprint': digest(canonical)}


def exposure_proof(row):
    """Use only a recorded generation_history that exactly matches prior messages."""
    from error_classification.evidence_staged_method.evidence.history_evidence import digest as history_digest, target_fingerprint
    recorded, history = row.get('generation_history'), row.get('history') or []
    if not isinstance(recorded, list):
        return None
    indices, cursor = [], 0
    for message in recorded:
        matches = [i for i in range(cursor, len(history)) if history[i] == message]
        if len(matches) != 1:
            return None  # ambiguous exposure stays unknown
        cursor = matches[0]+1
        indices.append(matches[0])
    messages = copy.deepcopy(recorded)+[{'role': 'user', 'content': row['question']}]
    return {'kind': 'recorded_chat_messages', 'target_fingerprint': target_fingerprint(row),
            'messages': messages, 'recorded_messages_sha256': history_digest(messages),
            'history_indices': indices, 'source': {'kind': 'recorded_generation_history_field',
                                                  'statement': 'Exact recorded prior messages; no exposure inferred from dialogue.'}}


def _verified_original_spans(scope_checks, original_case):
    """Extract Python-verified exact substrings from original records only."""
    if not isinstance(scope_checks, dict):
        return []
    orig_answer = (original_case or {}).get('original_rag_answer') or (original_case or {}).get('answer') or ''
    ctx_texts = [p.get('text', '') for p in ((original_case or {}).get('generation_context') or []) if isinstance(p, dict)]
    ret_texts = [p.get('text', '') for p in ((original_case or {}).get('retrieved_candidates') or []) if isinstance(p, dict)]
    verified = []
    for scope_name in ('answer', 'context', 'retrieved'):
        check = scope_checks.get(scope_name)
        if not isinstance(check, dict):
            continue
        cites = check.get('validated_citations') if check.get('validated_citations') is not None else check.get('citations', [])
        for cite in cites or []:
            if not isinstance(cite, dict):
                continue
            quote = cite.get('quote')
            if not isinstance(quote, str) or not quote.strip():
                continue
            if original_case is not None:
                if scope_name == 'answer' and quote not in orig_answer:
                    continue
                if scope_name == 'context' and ctx_texts and not any(quote in t for t in ctx_texts):
                    continue
                if scope_name == 'retrieved' and ret_texts and not any(quote in t for t in ret_texts):
                    continue
            verified.append({
                'scope': scope_name,
                'ref': cite.get('ref'),
                'item_id': cite.get('item_id'),
                'quote': quote,
            })
    return verified


def diagnostic_packet(record, condition, original_case=None):
    """Supply saved citation-safe observations; never import V3 classifier labels or human Gold."""
    from error_classification.ESEC.multi_turn.conditions import check_packet
    turns = record.get('turns', [])
    if (record.get('status') != 'complete' or not 1 <= len(turns) <= 6 or record.get('pending_question')
            or any(not turn.get('response', '').strip() or not turn.get('question_review', {}).get('accepted')
                   or turn.get('verification_complete') is not True
                   or set(turn.get('scope_checks', {})) != {'context', 'retrieved', 'answer'}
                   or 'fresh_answer_check' not in turn for turn in turns)):
        raise ValueError('Native interview has not finished with verified observations')
    observations, questions = [], []
    for i, turn in enumerate(record['turns'], 1):
        scope_checks = copy.deepcopy(turn.get('scope_checks', {}))
        fresh_check = copy.deepcopy(turn.get('fresh_answer_check', {}))
        if isinstance(fresh_check, dict):
            fresh_check['non_citable_lead'] = True
        questions.append({'id': turn['probe_id'], 'question': turn['question'], 'type': turn.get('category', 'diagnostic')})
        observations.append({
            'probe_id': turn['probe_id'],
            'question': turn['question'],
            'follow_up_answer': turn['response'],
            'follow_up_answer_non_citable_lead': True,
            'fresh_retrieval': (turn.get('rag_trace') or {}).get('fresh_retrieval', True),
            'verified_original_evidence': _verified_original_spans(scope_checks, original_case),
            'original_scope_checks': scope_checks,
            'fresh_answer_check': fresh_check,
        })
    if condition == 'b1':
        packet = {'subquestions': questions, 'xie_coverage': {'saved_static_observations': observations,
                   'scope': 'Static questions precommitted before probe execution; not a new classification.'}}
    else:
        packet = {'subquestions': questions, 'probe_observations': observations,
                  'dynamic_diagnostic_state': {'interview_status': record['status'],
                                               'termination_reason': record.get('termination_reason')},
                  'diagnostic_review_findings': []}
    check_packet(packet, condition.upper())
    return packet


def prepare(source, output, failure_data):
    from error_classification.ESEC.multi_turn.run import load_config
    from error_classification.evidence_staged_method.data.multiturn import build_mtrag_case_input, validate_mtrag_case
    source, output = source.resolve(), output.resolve()
    if output.exists() or source == output or source in output.parents:
        raise ValueError('Use a new output folder separate from the historical snapshot')
    selection = read(source/'selection.json')['selection']
    originals = {row['query_id']: row for row in read(source/'inputs.json')}
    identity = engine_identity()
    cfg = load_config()['run']
    config = {key: cfg[key] for key in ('model', 'api_base_url', 'temperature_policy', 'spend_budget_usd')}
    output.mkdir(parents=True)
    write(output/'inputs.json', list(originals.values()))
    write(output/'selection.json', {'selection': selection})
    write(output/'gold_metrics.json', {'cases': [{k: v for k, v in row.items() if k not in ('b1', 'b2')}
                                                for row in read(source/'gold_metrics.json')['cases']]})
    jobs, blocked, source_issues, rows_by_method = [], [], [], {}
    for number, meta in enumerate(selection, 1):
        method = meta['source_method'].removesuffix('_N')
        if method not in rows_by_method:
            path = failure_data/(method+'.jsonl')
            rows_by_method[method] = []
            for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rows_by_method[method].append(json.loads(line))
                except json.JSONDecodeError:
                    source_issues.append({'file': path.name, 'line': line_number, 'issue': 'Malformed source line; never used as a selected record'})
        matches = [row for row in rows_by_method[method] if row.get('id') == meta['conversation_id'] and row.get('turn') == meta['original_turn']]
        original = originals[meta['query_id']]
        reason = None
        if len(matches) != 1:
            reason = 'Original execution record is missing or ambiguous'
        elif matches[0]['question'] != original['question'] or matches[0]['answer'] != original['original_rag_answer']:
            reason = 'Original question/answer variant does not match the saved interview'
        for condition in ('b1', 'b2'):
            src = source/'arms'/condition/'cases'/f'case_{number:03d}'
            dst = output/'arms'/condition/'cases'/f'case_{number:03d}'
            for name in ('diagnostic_results.json', 'intent.json', 'static_plan.json', 'fairness_contract.json', 'controlled_replay.json'):
                if (src/name).is_file():
                    write(dst/name, read(src/name))
            if (src/'classification_input.json').is_file():
                write(dst/'diagnostic_input.json', read(src/'classification_input.json'))
        if reason:
            blocked.extend({'condition': condition, 'case': number, 'reason': reason} for condition in CONDITIONS)
            continue
        row = copy.deepcopy(matches[0])
        source_id = row['case_id']
        row['case_id'] = meta['query_id']  # verified conversation/turn/answer, with explicit alias provenance
        proof = exposure_proof(row)
        if proof is not None:
            row['generator_history_evidence'] = proof
        case = build_mtrag_case_input(row)
        validate_mtrag_case(case)
        write(output/'prepared_cases'/f'case_{number:03d}.json', case)
        write(output/'original_rows'/f'case_{number:03d}.json', row)
        for condition in CONDITIONS:
            packet = None
            if condition != 'b0':
                path = source/'arms'/condition/'cases'/f'case_{number:03d}'/'diagnostic_results.json'
                try:
                    records = read(path)
                    if len(records) != 1 or records[0]['query_id'] != meta['query_id']:
                        raise ValueError('Interview identity mismatch')
                    packet = diagnostic_packet(records[0], condition, original_case=case)
                except (ValueError, FileNotFoundError) as error:
                    blocked.append({'condition': condition, 'case': number, 'reason': str(error)})
                    continue
            write(output/'condition_evidence'/condition/f'case_{number:03d}.json', packet)
            jobs.append({'condition': condition, 'case': number, 'case_id': meta['query_id'], 'source_case_id': source_id,
                         'base_input_sha256': digest(case), 'evidence_sha256': digest(packet)})
    manifest = {'policy': POLICY, 'classifier_engine': 'mesec', 'matched_baseline': True,
                'version': 'Native16 · matched MESEC B0/B1/B2', 'arms': ['b1', 'b2'],
                'active_codes': [f'E{i}' for i in range(4, 17)], 'primary_alignment_exclusion': [15],
                'source_question_run': str(source), 'mesec_settings': config, 'engine_identity': identity,
                'jobs': jobs, 'blocked_jobs': blocked, 'source_issues': source_issues,
                'core_rules_changed': False, 'new_native_probes': 0}
    write(output/'experiment_manifest.json', manifest)
    update_completion(output, manifest, 'prepared_not_run')
    print(f'Prepared MESEC: {len(jobs)}/48 jobs; {len(blocked)} blocked; no model calls.', flush=True)
    return manifest


def result_path(output, condition, number):
    if condition == 'b0':
        return output/'cases'/f'case_{number:03d}'/'classification_result_b0.json'
    return output/'arms'/condition/'cases'/f'case_{number:03d}'/'classification_result.json'


def update_completion(output, manifest, status):
    counts = {condition: sum(result_path(output, condition, number).is_file() for number in range(1, 17)) for condition in CONDITIONS}
    write(output/'completion.json', {'status': status, 'classifier_engine': 'mesec',
         'completed_by_condition': counts, 'completed_jobs': sum(counts.values()), 'total_jobs': 48,
         'blocked_jobs': manifest['blocked_jobs']})


def final_checks(runner, row):
    from error_classification.ESEC.multi_turn import finalize as F
    records = {name: {} for name in F.CHECKS}
    for name, (policy, targets, prompt, validate, schema) in F.CHECKS.items():
        if row['case_id'] not in targets({row['case_id']: row}, [row['case_id']]):
            continue
        reply = runner.ask_json(stage=policy, prompt=prompt(row), validator=lambda value: isinstance(value, dict),
                                max_completion_tokens=4000, temperature=0, response_schema=schema)
        if reply.get('parsed') is None:
            raise RuntimeError('MESEC finalizer returned no valid response: '+name)
        status, errors = validate(reply['parsed'], row)
        records[name][row['case_id']] = {'policy': policy, 'status': status, 'errors': errors, 'raw': reply['parsed']}
    return records


def classify_case_with_mesec(
    row,
    packet,
    condition,
    *,
    model,
    api_base_url,
    key_env,
    cache_dir,
    checkpoint_dir,
    temperature_policy='send',
    spending_guard=None,
    policy=POLICY,
    engine_fingerprint=None,
    original_evidence_only=False,
):
    """Thread-safe locked MESEC + finalize.py execution for one case (safe across 6 workers)."""
    from error_classification.ESEC.multi_turn import run as mesec, conditions, finalize as F
    from error_classification.evidence_staged_method.data.multiturn import build_mtrag_case_input, validate_mtrag_case
    from error_classification.evidence_staged_method.pipeline import staged
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner

    row_copy = copy.deepcopy(row)
    proof = exposure_proof(row_copy)
    if proof is not None and not row_copy.get('generator_history_evidence'):
        row_copy['generator_history_evidence'] = proof
    case = build_mtrag_case_input(row_copy)
    validate_mtrag_case(case)

    with _MESEC_INSTALL_LOCK:
        mesec.install()

    cond_upper = condition.upper()
    packages = {}
    if original_evidence_only:
        if cond_upper != 'B2' or packet:
            raise ValueError('Original-evidence-only mode requires B2 and no supplementary packet')
    elif cond_upper != 'B0':
        conditions.check_packet(packet, cond_upper)
        packages = {case['case_id']: packet}

    basename = hashlib.sha256(case['case_id'].encode()).hexdigest()
    runner = MultiturnRunner(
        model, [], [],
        cache_namespace=policy,
        cache_path=Path(cache_dir) / f'{basename}.json',
        checkpoint_path=Path(checkpoint_dir) / condition / f'{basename}.jsonl',
        api_base_url=api_base_url,
        api_key_env=key_env,
        temperature_policy=temperature_policy,
        spending_guard=spending_guard,
    )
    try:
        with conditions.scoped(cond_upper, packages, source='prepared saved interviews'):
            classifier = staged.StagedFailureClassifier(
                runner, max_passes=2, max_failures=16,
                multiturn=True, multiturn_claim_batch_size=4,
            )
            prediction, audit = classifier.classify(case)
        with conditions.scoped('B0', {}, source=None):
            checks = final_checks(runner, row_copy)
            final, changed = F.finalize({case['case_id']: prediction}, {case['case_id']: row_copy}, checks)
        prediction = final[case['case_id']]
        prediction['classifier_engine'] = 'mesec'
        return {
            'engine': 'mesec',
            'condition': condition,
            'model': model,
            'case_id': case['case_id'],
            'base_input_sha256': digest(case),
            'evidence_sha256': digest(packet),
            'prediction': prediction,
            'audit': audit,
            'final_checks': checks,
            'final_changes': changed,
            'experiment_settings': {
                'policy': policy,
                'engine_fingerprint': engine_fingerprint,
                'max_passes': 2,
                'claim_batch_size': 4,
                'original_evidence_only': original_evidence_only,
            },
            'usage': runner.usage,
            'api_calls': runner.api_calls,
            'cache_hits': runner.cache_hits,
        }
    finally:
        runner.client.close()


def execute(output):
    from error_classification.ESEC.multi_turn import run as mesec, conditions, finalize as F
    from error_classification.evidence_staged_method.pipeline import staged
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
    from error_classification.evidence_staged_method.api.spending import SpendingGuard, check_openrouter_allowance
    manifest = read(output/'experiment_manifest.json')
    if manifest['policy'] != POLICY or engine_identity()['canonical_source_fingerprint'] != manifest['engine_identity']['canonical_source_fingerprint']:
        raise ValueError('MESEC engine changed since preparation; prepare a new run')
    cfg = manifest['mesec_settings']
    mesec.load_key(mesec.load_config()['run'])
    key_env = next((name for name in ('JEV_API_KEY', 'OPENROUTER_API_KEY') if os.environ.get(name)), None)
    if key_env is None:
        raise RuntimeError('Configure JEV_API_KEY or OPENROUTER_API_KEY in this process; no API requests made')
    guard = SpendingGuard(cfg['spend_budget_usd'])
    write(output/'spending_preflight.json', check_openrouter_allowance(cfg['api_base_url'], os.environ[key_env], cfg['spend_budget_usd']))
    mesec.install()
    update_completion(output, manifest, 'running')
    try:
        for job in manifest['jobs']:
            condition, number = job['condition'], job['case']
            case = read(output/'prepared_cases'/f'case_{number:03d}.json')
            packet = read(output/'condition_evidence'/condition/f'case_{number:03d}.json')
            if digest(case) != job['base_input_sha256'] or digest(packet) != job['evidence_sha256']:
                raise ValueError('Prepared MESEC input changed')
            identity = digest([manifest['engine_identity']['canonical_source_fingerprint'], cfg, job])
            path = result_path(output, condition, number)
            if path.exists():
                saved = read(path)
                if saved.get('engine') != 'mesec' or saved.get('input_sha256') != identity:
                    raise ValueError('Saved output does not match this MESEC input')
                continue
            conditions.configure('B0')
            if condition != 'b0':
                conditions.check_packet(packet, condition.upper())
                conditions.STATE.update(condition=condition.upper(), packages={case['case_id']: packet}, source='prepared saved interviews')
            basename = hashlib.sha256(case['case_id'].encode()).hexdigest()
            runner = MultiturnRunner(cfg['model'], [], [], cache_namespace=POLICY,
                cache_path=output/'.request_cache'/f'{basename}.json',
                checkpoint_path=output/'request_checkpoints'/condition/f'{basename}.jsonl',
                api_base_url=cfg['api_base_url'], api_key_env=key_env, temperature_policy=cfg['temperature_policy'],
                spending_guard=guard)
            try:
                classifier = staged.StagedFailureClassifier(runner, max_passes=2, max_failures=16,
                                                            multiturn=True, multiturn_claim_batch_size=4)
                prediction, audit = classifier.classify(case)
                conditions.configure('B0')  # adopted final checks have no supplementary block in every condition
                checks = final_checks(runner, read(output/'original_rows'/f'case_{number:03d}.json'))
                final, changed = F.finalize({case['case_id']: prediction},
                    {case['case_id']: read(output/'original_rows'/f'case_{number:03d}.json')}, checks)
                prediction = final[case['case_id']]
                prediction['classifier_engine'] = 'mesec'
                write(path, {'engine': 'mesec', 'condition': condition, 'model': cfg['model'],
                             'case_id': case['case_id'], 'input_sha256': identity,
                             'base_input_sha256': job['base_input_sha256'], 'prediction': prediction,
                             'audit': audit, 'final_checks': checks, 'final_changes': changed,
                             'experiment_settings': {'policy': POLICY, 'engine_fingerprint': manifest['engine_identity']['canonical_source_fingerprint'],
                                                      'max_passes': 2, 'claim_batch_size': 4},
                             'usage': runner.usage, 'api_calls': runner.api_calls, 'cache_hits': runner.cache_hits})
                print('MESEC', condition.upper(), number, prediction['final_detection']['failures'], flush=True)
            finally:
                conditions.configure('B0')
                runner.client.close()
                write(output/'spending_usage.json', guard.snapshot())
            update_completion(output, manifest, 'running')
    except Exception as error:
        write(output/'execution_error.json', {'error_type': type(error).__name__})
        update_completion(output, manifest, 'incomplete')
        raise
    update_completion(output, manifest, 'complete' if not manifest['blocked_jobs'] else 'partial')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'result/question_generation/native16_v3_fair_20261212_r3')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'result/question_generation/native16_mesec_matched_20261212')
    parser.add_argument('--failure-data', type=Path, default=ROOT/'Failure_data/RAG_N')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.output_dir.exists():
        prepare(args.source, args.output_dir, args.failure_data)
    else:
        manifest = read(args.output_dir/'experiment_manifest.json')
        if manifest.get('policy') != POLICY:
            parser.error('Output folder belongs to another experiment')
    if args.execute:
        execute(args.output_dir)


if __name__ == '__main__':
    main()
