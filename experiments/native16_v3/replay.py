"""Bounded conditional native replay; no fresh retrieval or historical causal claim."""
from common import digest, read, require, write
from contracts import catalog, citations
from prompts import pack
from api import ContractError

REPLAY_PLAN = '''Decide whether one preselected original passage can be tested as
a distractor without deleting essential support. The suspect is fixed by the
accepted interview candidate; do not choose a different target. Identify a second
nonessential selected passage as removal control, with roughly comparable length,
and quote the useful support that must remain in both conditions. If the suspect
mixes essential support, there is no useful original support to retain, the control
is inadequate, or no semantic distraction mechanism is visible, return eligible=false.
Reference-document membership/counts do not establish relevance or harm.
Return {"eligible":true|false,"reason":"...","suspect_ref":"fixed ref",
 "control_ref":"context_N or null","preserved_support_refs":["context_N"],
 "support_citations":[{"ref":"context_N","quote":"exact useful support"}],
 "mixed_content_risk":true|false}. No E-label or expected answer.'''


def validate_plan(value, sources, suspect):
    require(isinstance(value, dict) and isinstance(value.get('eligible'), bool), 'Invalid replay eligibility')
    require(isinstance(value.get('reason'), str) and value['reason'].strip(), 'Replay needs reason')
    if not value['eligible']:
        return value
    require(value.get('suspect_ref') == suspect, 'Replay suspect must remain the preselected target')
    control = value.get('control_ref')
    keep = value.get('preserved_support_refs')
    require(control in sources and control != suspect, 'Control must be a different original selected passage')
    require(isinstance(keep, list) and keep and set(keep) <= set(sources), 'Preserve actual original support')
    require(not set(keep) & {control, suspect}, 'Do not remove preserved support')
    checked = citations(value.get('support_citations'), sources, {'generation_context'})
    require(set(keep) <= {c['ref'] for c in checked}, 'Quote preserved support')
    require(value.get('mixed_content_risk') is False, 'Whole-passage deletion cannot isolate mixed-content effects')
    lengths = [max(1, len(sources[ref]['text'].split())) for ref in (control, suspect)]
    require(max(lengths) / min(lengths) <= 2, 'Removal control length differs by more than factor two')
    return value


def run_replay(case, meta, record, folder, model, pilot, env, gpu, options, progress=None):
    path = folder / 'controlled_replay.json'
    if path.exists():
        return read(path)
    candidates = [turn['candidate'] for turn in record['turns'] if turn['candidate'].get('suspect_context_refs')]
    if not candidates:
        result = {'status': 'not_requested', 'reason': 'No preselected original-context suspect', 'fresh_retrieval': False}
        write(path, result)
        return result
    suspect = candidates[0]['suspect_context_refs'][0]
    sources = {k: v for k, v in catalog(case).items() if v['source'] == 'generation_context'}
    try:
        plan = model.ask('replay_review', 'fixed_suspect_control', pack(REPLAY_PLAN,
            {'intent': record['intent'], 'suspect_ref': suspect, 'candidate': candidates[0],
             'original_answer': case['original_rag_answer'], 'source_catalog': sources}),
            lambda value: validate_plan(value, sources, suspect), tokens=2200, repairs=1)
    except ContractError as error:
        result = {'status': 'not_identifiable', 'reason': 'Replay plan failed its evidence contract.',
            'validation_error': str(error), 'fresh_retrieval': False, 'historical_equivalence_verified': False}
        write(path, result)
        return result
    if not plan['eligible']:
        result = {'status': 'not_identifiable', 'plan': plan, 'fresh_retrieval': False,
                  'historical_equivalence_verified': False}
        write(path, result)
        return result
    history = meta['conversation_history']
    question = case['original_question']
    variants = [('baseline', None), ('remove_suspect', suspect), ('remove_control', plan['control_ref'])]
    answers = []
    executor = pilot.NativeAnswerer(meta, folder, env, gpu, options)
    for name, remove in variants:
        root = folder / 'replays' / name
        root.mkdir(parents=True, exist_ok=True)
        task_id = f'{meta["query_id"]}:v3:{name}'
        selected = [{'id': value['item_id'], 'text': value['text'], 'title': ''}
                    for ref, value in sources.items() if ref != remove]
        request = {'task_id': task_id, 'question': question, 'history': history,
            'backend': meta['backend'], 'mtrag_fallback': meta['mtrag_fallback'],
            **{k: meta[k] for k in ('answer_variant', 'answer_system_prompt') if k in meta}}
        row = {'task_id': task_id, 'conversation_id': meta['conversation_id'],
            'dataset_turn': meta['original_turn'], 'domain': meta['domain'],
            'user_history': [m['content'] for m in history if m['role'] == 'user'] + [question],
            'raw_user_query': question, 'retrieval_query': case.get('generation_query') or question,
            'retrieval_status': 'retrieved', 'selected_passages': selected, 'candidates': selected}
        for target, value in [(root/'request.json', request), (root/'replay_identity.json', {'row_sha256': digest(row),
                'request_sha256': digest(request), 'fresh_retrieval': False})]:
            if target.exists():
                require(read(target) == value, 'Replay checkpoint identity changed')
            else:
                write(target, value)
        filename = 'retrieval.jsonl' if meta['backend'] == 'raptor' else f'{meta["backend"]}.reranked.jsonl'
        import json
        trace = root / filename
        if trace.exists():
            require(json.loads(trace.read_text().strip()) == row, 'Replay selection changed')
        else:
            trace.write_text(json.dumps(row, ensure_ascii=False) + '\n')
        answer_path = root / 'answer.json'
        if answer_path.exists() and read(answer_path).get('status') != 'answered':
            import time
            answer_path.rename(root / f'answer.incomplete-{time.time_ns()}.json')
        if not answer_path.exists():
            if progress:
                progress(phase='conditional_replay', variant=name)
            with gpu.slot():
                executor.execute_stage(root, 'answer', meta['backend'])
        answer = read(answer_path)
        require(answer.get('task_id') == task_id and answer.get('status') == 'answered'
                and answer.get('answer', '').strip(), 'Replay answer incomplete; preserve checkpoint')
        answers.append({'condition': name, 'removed_ref': remove, 'answer': answer['answer'],
            'generation_messages_sha256': digest(answer['generation_messages']),
            'generation_passages_sha256': digest(answer['generation_passages']), 'answer_model': answer['answer_model']})
    result = {'status': 'conditional_replay_completed', 'fresh_retrieval': False,
        'original_question_unchanged': True, 'original_history_unchanged': True,
        'historical_equivalence_verified': False, 'plan': plan, 'results': answers,
        'baseline_matches_original_text': answers[0]['answer'].strip() == case['original_rag_answer'].strip(),
        'limitations': ['The native replay model/prompt is not certified identical to the historical generator.',
            'One baseline and two matched-count removals; position and residual length effects are not eliminated.',
            'Use as conditional diagnostic evidence, never certification of historical causality.']}
    write(path, result)
    return result
