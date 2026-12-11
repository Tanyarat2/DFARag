"""Resolve explicit native conversation/turn selections without model reference access."""
import json
from pathlib import Path

from .inputs import load_cases
from .live_raptor import read, sha


METHODS = {'Raptor_N': 'raptor', 'HippoRag_N': 'hipporag2',
           'Vector_N': 'vector', 'SelfRAG_N': 'selfrag'}


def prepare_cases(config_path, repository):
    config = read(config_path)
    registry_path = repository / config['registry']
    registry = {number: cid for cid, number in read(registry_path).items()}
    sources = {name: repository / path for name, path in config['sources'].items()}
    source_rows = {name: read(path) for name, path in sources.items()}
    normalized_raptor = {r['query_id']: r for r in load_cases(
        sources['Raptor_N'], len(source_rows['Raptor_N']))}
    selfrag_path = repository / config['selfrag_generation_source']
    with selfrag_path.open(encoding='utf-8') as stream:
        selfrag = {(r['conversation_id'], r['turn']): r
                   for line in stream if line.strip() for r in [json.loads(line)]}
    cases, seen = [], set()
    for method, number, turn in config['cases']:
        cid = registry[number]
        key = (method, cid, turn)
        if method not in METHODS or type(turn) is not int or turn < 1 or key in seen:
            raise ValueError(f'Invalid or duplicate selected case: {key}')
        seen.add(key)
        if method == 'Raptor_N':
            matches = [r for r in source_rows[method] if r['id'] == cid and r['turn'] == turn]
            if len(matches) != 1:
                raise ValueError(f'Expected one source record for {method} {number} T{turn}')
            original = matches[0]
            case = dict(normalized_raptor[original['case_id']])
            domain = original['domain']
            fallback = False
        else:
            matches = [r for r in source_rows[method] if r['id'] == cid]
            if len(matches) != 1:
                raise ValueError(f'Expected one conversation for {method} {number}')
            original = matches[0].get('input', matches[0])
            messages = original['conversation']
            current = 2 * (turn - 1)
            if current + 1 >= len(messages) or any(
                    m['role'] != ('user' if i % 2 == 0 else 'assistant')
                    for i, m in enumerate(messages[:current + 2])):
                raise ValueError(f'Unavailable or nonalternating native turn: {method} {number} T{turn}')
            case = {'query_id': f'{method}:{cid}#{turn}',
                    'question': messages[current]['content'],
                    'original_rag_answer': messages[current + 1]['content'],
                    'conversation_history': [dict(role=m['role'], content=m['content'])
                                             for m in messages[:current]],
                    'generation_context': [{'chunk_id': f'context_{i}', 'text': text}
                                           for i, text in enumerate(original['contexts'][turn - 1], 1)],
                    'context_provenance': {'source_field': 'contexts',
                                           'scope': 'saved_generator_context_only',
                                           'historical_index_identity': 'unverified'}}
            domain = original['metadata']['dataset']
            fallback = True
        if not case['original_rag_answer'] or not case['question']:
            raise ValueError(f'Original answer/question missing: {method} {number} T{turn}')
        case.update(conversation_id=cid, conversation_number=number, original_turn=turn,
                    source_method=method, backend=METHODS[method], domain=domain,
                    mtrag_fallback=fallback)
        if method == 'SelfRAG_N':
            trace = selfrag[(cid, turn)]
            if (trace['status'] != 'answered' or trace['answer'] != case['original_rag_answer']
                    or trace['raw_user_query'] != case['question']
                    or trace['answer_history'] != case['conversation_history']
                    or [p['text'] for p in trace['generation_passages']] !=
                       [p['text'] for p in case['generation_context']]):
                raise ValueError(f'SelfRAG generation trace does not match selected source: {number} T{turn}')
            if 'Qwen3-8B' not in trace['answer_model']:
                raise ValueError('Selected SelfRAG variant requires its recorded Qwen answer model')
            case['answer_system_prompt'] = trace['generation_messages'][0]['content']
            case['answer_variant'] = 'selfrag_selection_qwen_answer'
        cases.append(case)
    provenance = {str(path.relative_to(repository)): sha(path)
                  for path in [registry_path, *sources.values(), selfrag_path]}
    return cases, provenance
