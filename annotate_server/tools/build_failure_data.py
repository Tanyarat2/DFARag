"""Export reviewed RAG failures with native evidence and no human annotation fields."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from conversation_numbers import numbers_for
from failure_taxonomy import DEFINITIONS
from make_annotation import (MULTI_TURN3_RUNS, find_turn, gold_evidence, load_output,
                             retrieval_backend, turn_texts)
from make_result_review import read_annotations, skip_incorrect
from run_catalog import ANNOTATORS, ROOT, runs_for_dataset


def decision_codes(record):
    return set(record.get('failure_types') or
               ([record['failure_type']] if record.get('failure_type') else []))


def is_failure_decision(record):
    codes = decision_codes(record)
    return bool(codes) and codes <= set(DEFINITIONS) and record.get('human_label') in (None, '', 'incorrect')


def retained_keys(profiles, minimum_failure_reviewers=len(ANNOTATORS)):
    """Count distinct reviewers with explicit E-label decisions."""
    candidates = set.union(*(set(profiles[name]) for name in ANNOTATORS))
    kept = {key for key in candidates
            if sum(is_failure_decision(profiles[name].get(key, {})) for name in ANNOTATORS)
            >= minimum_failure_reviewers}
    return kept, candidates - kept


def file_info(path, root):
    return {'file': path.relative_to(root).as_posix(),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def history_for(conversation, turn):
    history, pending = [], []
    ordinal = 0
    for message in conversation:
        pending.append(message)
        if message['role'] == 'assistant':
            ordinal += 1
            if ordinal == turn:
                return deepcopy(history), deepcopy(pending)
            history.extend(pending)
            pending = []
    raise ValueError(f'Conversation has no assistant turn {turn}')


def native_records(path, root):
    raw = path.read_bytes()
    source = {'file': path.relative_to(root).as_posix(),
              'sha256': hashlib.sha256(raw).hexdigest()}
    records = {}
    for line, text in enumerate(raw.decode('utf-8-sig').split(chr(10)), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        key = (row['conversation_id'], str(row['turn']), row['task_id'])
        records.setdefault(key, []).append((row, dict(source, line=line)))
    return records, source


def match_native(index, cid, turn, task_id, question, answer, contexts, rag, domain, backend):
    matches = []
    for row, source in index.get((cid, str(turn), task_id), []):
        if (retrieval_backend(row.get('method') or backend) == retrieval_backend(rag)
                and row.get('domain') == domain
                and (row.get('question') or row.get('raw_user_query')) == question
                and row.get('answer') == answer
                and [p['text'] for p in row.get('selected_passages', [])] == contexts):
            matches.append((row, source))
    if len(matches) != 1:
        raise ValueError(f'Expected one matching native RAG turn for {rag}/{task_id}; found {len(matches)}')
    return matches[0]


def build(root, *, methods=None, dataset='RAG', minimum_failure_reviewers=len(ANNOTATORS),
          omit_exhausted_conversations=False):
    root = Path(root).resolve()
    if dataset not in ('RAG', 'RAG_N'):
        raise ValueError('Select the RAG or RAG_N dataset.')
    if not 1 <= minimum_failure_reviewers <= len(ANNOTATORS):
        raise ValueError('Minimum failure reviewers must be from 1 to ' + str(len(ANNOTATORS)))
    native_dir = 'multi-turn-n' if dataset == 'RAG_N' else 'multi-turn3'
    discovered = runs_for_dataset(dataset, root / 'judge_run/runs')
    selected = discovered if methods is None else {n: discovered[n] for n in methods if n in discovered}
    if methods is not None and set(methods) != set(selected):
        raise ValueError('Select only existing RAG runs: ' + ', '.join(discovered))
    gold_path = root / 'judge_run/gold_support.json'
    gold_index = json.loads(gold_path.read_text(encoding='utf-8'))
    sources = {gold_path.relative_to(root).as_posix(): file_info(gold_path, root)}
    registry = root / 'annotate_server/conversation_numbers.json'
    if registry.is_file():
        sources[registry.relative_to(root).as_posix()] = file_info(registry, root)
    outputs, summaries = {}, {}
    for method, run in selected.items():
        profiles, warnings = read_annotations(root / 'Annotate_result' / method, run)
        if warnings:
            raise ValueError('; '.join(warnings))
        for name in ANNOTATORS:
            path = root / 'Annotate_result' / method / f'annotations_{run}_{name}.json'
            if path.exists():
                sources[path.relative_to(root).as_posix()] = file_info(path, root)
        keys, omitted = retained_keys(profiles, minimum_failure_reviewers)
        summaries[method] = {'run': run, 'annotated_turns': len(keys | omitted),
                            'omitted_annotation_turns': len(omitted),
                            'omitted_judge_turns': 0, 'retained_turns': 0}
        if not keys and not omit_exhausted_conversations:
            continue
        work = root / 'judge_run/runs' / run
        input_path = work / 'input.json'
        inputs = {r['id']: r for r in json.loads(input_path.read_text(encoding='utf-8'))}
        judged, judge_file = load_output(work, 'mtrag')
        if not judged or not judge_file:
            raise ValueError('No saved judge output for reviewed RAG run ' + run)
        judge_path = work / judge_file
        exhausted = set()
        if omit_exhausted_conversations:
            for cid, review in judged.items():
                turns = review.get('evaluation', {}).get('turn_evaluations', [])
                incorrect = [f"{cid}#{turn['turn']}" for turn in turns
                             if isinstance(turn, dict) and turn.get('label') == 'incorrect']
                if incorrect and all(any(skip_incorrect(profile.get(key, {})) for profile in profiles.values())
                                     for key in incorrect):
                    exhausted.add(cid)
            summaries[method]['exhausted_conversations'] = len(exhausted)
        backend = MULTI_TURN3_RUNS.get(method, method.casefold())
        paths = [p for p in (root / 'dataset' / native_dir).glob('*.jsonl')
                 if p.stem.casefold() == backend.casefold()]
        if len(paths) != 1:
            raise ValueError(f'Expected one dataset/{native_dir} source for {method}')
        native, native_source = native_records(paths[0], root)
        for path in (input_path, judge_path):
            sources[path.relative_to(root).as_posix()] = file_info(path, root)
        sources[native_source['file']] = native_source
        numbers = numbers_for(inputs)
        rows = []
        for key in sorted(keys, key=lambda k: (int(numbers[k.rsplit('#', 1)[0]][1:]), int(k.rsplit('#', 1)[1]))):
            cid, ordinal = key.rsplit('#', 1)
            if cid in exhausted:
                continue
            turn = int(ordinal)
            source = inputs[cid]
            record = judged.get(cid)
            evaluation = find_turn(record, turn)
            if evaluation is None or evaluation.get('label') != 'incorrect':
                summaries[method]['omitted_judge_turns'] += 1
                continue
            judge_input = record.get('input')
            if (not isinstance(judge_input, dict) or judge_input.get('id', cid) != cid or
                    {k: v for k, v in source.items() if k != 'id'} !=
                    {k: v for k, v in judge_input.items() if k != 'id'}):
                raise ValueError('Saved judge input differs from current RAG input: ' + key)
            question, answer = turn_texts(source['conversation'])[turn - 1]
            metadata = source.get('metadata', {})
            dataset_turn = (metadata.get('turn_ids') or list(range(1, turn + 1)))[turn - 1]
            task_id = f'{cid}<::>{dataset_turn}'
            domain = metadata.get('collection') or metadata.get('dataset')
            rag = metadata.get('rag') or backend
            contexts = source['contexts'][turn - 1]
            raw, provenance = match_native(native, cid, dataset_turn, task_id, question, answer,
                                           contexts, rag, domain, backend)
            gold = source['ground_truth_answers'][turn - 1]
            support = gold_evidence(gold_index, task_id, question, gold)
            if support['status'] != 'available':
                raise ValueError('Missing or mismatched gold reference for ' + task_id)
            history, current = history_for(source['conversation'], turn)
            candidates = deepcopy(raw.get('candidates'))
            if not isinstance(candidates, list):
                raise ValueError('Native candidates are not recorded for ' + task_id)
            ranked = (sorted(deepcopy(candidates), key=lambda d: d['rerank_rank'])
                      if all(isinstance(d.get('rerank_rank'), int) for d in candidates) else None)
            selected_passages = deepcopy(raw['selected_passages'])
            rows.append({
                'case_id': f'{method}:{key}', 'dataset': dataset, 'method': method, 'run': run,
                'id': cid, 'conversation_id': cid, 'conversation_number': numbers[cid],
                'turn': turn, 'dataset_turn': dataset_turn, 'task_id': task_id, 'domain': domain,
                'question': question, 'answer': answer, 'history': history,
                'conversation': history + current,
                'generation_history': deepcopy(raw.get('answer_history')),
                'gold': gold, 'gold_answers': deepcopy(gold_index['tasks'][task_id]['gold_answers']),
                'gold_documents': support['documents'], 'gold_support': support,
                'answerability': (source.get('answerability') or [None] * turn)[turn - 1],
                'idk': evaluation.get('scores', {}).get('idk'),
                'contexts': deepcopy(contexts), 'selected_passages': selected_passages,
                'retrieval_query': raw.get('retrieval_query'), 'retriever': deepcopy(raw.get('retriever')),
                'retrieved_documents': candidates, 'original_retrieved_candidates': deepcopy(candidates),
                'reranker': deepcopy(raw.get('reranker')), 'reranked_documents': ranked,
                'original_reranking_trace': {'reranker': deepcopy(raw.get('reranker')),
                    'documents': deepcopy(ranked), 'selected_passages': deepcopy(selected_passages)},
                'generation_trace': {'status': 'exact_match', 'sources': [provenance], 'turn': deepcopy(raw)},
                'input_metadata': deepcopy(metadata),
                'judge_evaluation': deepcopy(evaluation), 'judge_metadata': deepcopy(record.get('judge')),
                'provenance': {'input': input_path.relative_to(root).as_posix(),
                               'judge': judge_path.relative_to(root).as_posix(),
                               'native': provenance, 'gold': gold_path.relative_to(root).as_posix()},
            })
        summaries[method].update(retained_turns=len(rows),
            retained_conversations=len({r['id'] for r in rows}),
            gold_document_count=sum(len(r['gold_documents']) for r in rows),
            full_gold_document_count=sum(bool(d.get('full_document')) for r in rows for d in r['gold_documents']))
        if rows:
            outputs[method] = rows
    cohort = 'Every turn requires E1-E16 decisions from PS, KH and WN and a saved incorrect RAG judge result.'
    annotation_filter = 'Omit missing/undecided reviews, any excluded/not_a_failure/correct decision, and all non-E special outcomes.'
    if minimum_failure_reviewers < len(ANNOTATORS):
        cohort = f'Every turn requires E1-E16 decisions from at least {minimum_failure_reviewers} distinct reviewers and a saved incorrect RAG judge result.'
        annotation_filter = 'Omit turns below the failure reviewer minimum and turns without a saved incorrect judge result.'
    manifest = {'schema_version': 3, 'dataset': dataset, 'annotation_source': 'Annotate_result',
        'selected_methods': list(selected), 'human_annotations_in_records': False,
        'cohort': cohort,
        'filter': annotation_filter,
        'history_policy': 'history contains prior input messages only; conversation ends at the exported answer. Exact recorded generator history is also retained.',
        'retrieval_policy': f'Candidates, selected passages, ranks/scores, reranker configuration and the entire generation record come only from the matching dataset/{native_dir} RAG and turn. No other run is substituted.',
        'gold_document_policy': 'Original reference passages are preserved without truncation. full_document is null when no local document-level index resolves the source.',
        'methods': summaries, 'sources': list(sources.values())}
    return outputs, manifest


def dumps(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10)).encode('utf-8')


def publish(root, output, methods=None, replace=False):
    from tools.validate_failure_data import validate
    root, output = Path(root).resolve(), Path(output).absolute()
    if output.is_symlink() or output == root or root not in output.parents:
        raise ValueError('Output must be a regular directory inside the repository root')
    if output.exists() and not replace:
        raise ValueError('Output exists; use --replace to back it up and publish a new snapshot')
    records, manifest = build(root, methods=methods)
    if not manifest['selected_methods']:
        raise ValueError('No RAG runs are available; existing output was preserved')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    backup = None
    try:
        temporary.chmod(output.stat().st_mode & 0o777 if output.exists() else 0o755)
        for method, rows in records.items():
            payload = dumps(rows)
            (temporary / (method + '.json')).write_bytes(payload)
            manifest['methods'][method]['output'] = {'file': method + '.json', 'sha256': hashlib.sha256(payload).hexdigest()}
        (temporary / 'manifest.json').write_bytes(dumps(manifest))
        (temporary / 'README.md').write_text(
            '# Reviewed RAG failure data' + chr(10) * 2 +
            'This snapshot uses only RAG data and Annotate_result/<RAG>/annotations_<RAG>_<profile>.json. '
            'Every turn has an incorrect saved judge result and E1-E16 decisions from all three reviewers. '
            'Any excluded/no-failure/correct, missing, undecided or non-E outcome omits the turn. '
            'Human annotation identities, labels, notes, flags and evidence quotes are not included in records.' + chr(10) * 2 +
            'Records preserve conversation/task IDs, prior history, current question/answer, original generation history, '
            'selected context, native candidates and reranking metadata, gold answers/documents, and saved judge scores. '
            'The full matching dataset/multi-turn3 record is retained without truncation. '
            'No Conversation_, convos_ or C_ run or later retrieval experiment supplies these records. '
            'Unreviewed RAGs have counts in manifest.json but no empty dataset file.' + chr(10) * 2 +
            'Rebuild: `python3 -B annotate_server/manage.py build-failures --replace`' + chr(10) +
            'Validate: `python3 -B annotate_server/manage.py validate-failures`' + chr(10), encoding='utf-8')
        validate(root, temporary)
        if output.exists():
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            backup = root / 'outputs/failure_data_backups' / (output.name + '_' + stamp)
            backup.parent.mkdir(parents=True, exist_ok=True)
            os.replace(output, backup)
        try:
            os.replace(temporary, output)
        except BaseException:
            if backup is not None:
                os.replace(backup, output)
            raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    for method, rows in records.items():
        print(f'{method}: {len(rows)} reviewed RAG failure turns published')
    if backup:
        print('Previous snapshot preserved: ' + str(backup))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'Failure_data')
    parser.add_argument('--method', action='append', help='Limit to a named RAG; repeat for multiple RAGs')
    parser.add_argument('--replace', action='store_true', help='Back up the existing snapshot before replacement')
    args = parser.parse_args(argv)
    publish(args.root, args.output, args.method, args.replace)


if __name__ == '__main__':
    main()
