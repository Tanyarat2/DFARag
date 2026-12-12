"""Project original turn evidence into B2 without gold or human failure labels."""
import json
from itertools import islice
from pathlib import Path


def context_fields(row):
    """Only use saved generator context, never a later experiment's candidates."""
    field = next((name for name in ('selected_passages', 'contexts', 'generation_context', 'reranked')
                  if name in row and row[name] is not None), None)
    if field is None:
        field = next((name for name in ('selected_passages', 'contexts', 'generation_context', 'reranked')
                      if name in row), None)
    if field is None:
        return {}
    raw = row[field]
    passages = None
    if raw is not None:
        if not isinstance(raw, list):
            raise ValueError(f'{field} must be a passage list or null')
        passages = []
        for index, item in enumerate(raw, 1):
            if isinstance(item, str):
                passage = {'chunk_id': f'context_{index}', 'text': item}
            elif isinstance(item, dict) and isinstance(item.get('text'), str):
                passage = {'chunk_id': str(item.get('chunk_id') or item.get('id') or f'context_{index}'),
                           'text': item['text']}
                if isinstance(item.get('title'), str):
                    passage['title'] = item['title']
            else:
                raise ValueError(f'{field} passage {index} needs text')
            passages.append(passage)
        # Failure_data records contain both representations. Do not silently
        # attach passages that differ from the actual selected text/order.
        if field == 'selected_passages' and row.get('contexts') is not None:
            if row['contexts'] != [passage['text'] for passage in passages]:
                raise ValueError('selected_passages and contexts disagree; verify the original turn evidence')
    return {'generation_context': passages,
            'context_provenance': {
                'source_field': field, 'scope': 'saved_generator_context_only',
                'historical_index_identity': 'unverified',
                'note': 'Not an original retrieval candidate pool or proof of corpus-wide absence.'}}


def iter_case_rows(path):
    path = Path(path)
    if path.suffix.lower() == '.jsonl':
        with path.open(encoding='utf-8-sig') as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix.lower() == '.json':
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(rows, list):
            raise ValueError('Input JSON must contain an array of cases')
        yield from rows
    else:
        raise ValueError('B2 input must be a .json array or .jsonl file')


def load_cases(path, limit=1):
    if limit < 1:
        raise ValueError('limit must be positive')
    rows = list(islice(iter_case_rows(path), limit))
    if not rows:
        raise ValueError(f'No cases found in {path}')
    cases = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f'Row {number} must be an object')
        case_id = row.get('query_id', row.get('case_id'))
        question = row.get('question', row.get('original_question'))
        if 'original_rag_answer' in row:
            answer = row['original_rag_answer']
        elif 'rag_answer_final' in row:
            answer = row['rag_answer_final']
        elif 'case_id' in row and 'gold' in row:
            # Failure_data.answer is the RAG answer; annotation JSONL.answer is
            # the gold answer. Never fall back to that gold field implicitly.
            answer = row.get('answer')
        else:
            raise ValueError(f'Row {number} needs original_rag_answer, rag_answer_final, or a Failure_data record')
        if case_id is None or not str(case_id).strip():
            raise ValueError(f'Row {number} needs query_id or case_id')
        if any(not isinstance(value, str) or not value.strip() for value in (question, answer)):
            raise ValueError(f'Row {number} needs a nonempty question and original RAG answer')
        history = row.get('conversation_history', row.get('history', []))
        if not isinstance(history, list) or any(
            not isinstance(message, dict) or not isinstance(message.get('role'), str)
            or not isinstance(message.get('content'), str) for message in history
        ):
            raise ValueError(f'Row {number} history must be a list of role/content messages')
        cases.append({'query_id': str(case_id), 'question': question,
                      'original_rag_answer': answer,
                      'conversation_history': [{'role': message['role'], 'content': message['content']}
                                               for message in history],
                      **context_fields(row)})
    if len({case['query_id'] for case in cases}) != len(cases):
        raise ValueError('Selected input cases contain duplicate IDs')
    return cases
