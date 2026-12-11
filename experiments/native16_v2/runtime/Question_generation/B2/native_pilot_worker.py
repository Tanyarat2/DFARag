"""One isolated stage of the four native RAG methods; no question-generation calls."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('rewrite', 'retrieve', 'rerank', 'answer'))
    parser.add_argument('--probe-dir', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.native_root))
    from scripts import raptor_conversation_rerun as raptor
    from scripts import mtrag_history_remaining as native
    root = args.probe_dir
    request = json.loads((root / 'request.json').read_text(encoding='utf-8'))
    method = request['backend']
    if args.stage == 'rewrite':
        raptor.rewrite(root, native.QWEN)
        return
    if args.stage == 'retrieve':
        if method == 'raptor':
            raptor.retrieve(root, args.native_root, native.PREVIOUS / 'assets/mpnet', native.BGE)
        elif method == 'hipporag2':
            from .hippo_snapshot import mount_private_source
            domains = {row['domain'] for row in raptor.inputs(root)}
            native.PREVIOUS = mount_private_source(root, native.PREVIOUS, domains)
            native.hippo_candidates(root)
        elif method == 'vector':
            import srcs.rag.openai_vector as vector
            from .openrouter_embeddings import OpenRouterQueryEncoder
            vector.OpenAIEmbeddingEncoder = OpenRouterQueryEncoder
            native.faiss_candidates(root, method, native.PREVIOUS / 'assets/vector')
        elif method == 'selfrag':
            native.faiss_candidates(root, method)
        else:
            raise ValueError(f'Unsupported native method: {method}')
        return
    if args.stage == 'rerank':
        if method == 'selfrag':
            native.selfrag_rerank(root)
        elif method != 'raptor':
            native.bge_rerank(root, method)
        return

    from srcs.generators.native import raptor_answer_messages
    from srcs.generators.vector_qwen import wire_messages
    from srcs.rag.base import RetrievedPassage
    filename = 'retrieval.jsonl' if method == 'raptor' else f'{method}.reranked.jsonl'
    rows = raptor.records(root / filename)
    if len(rows) != 1 or rows[0]['task_id'] != request['task_id']:
        raise ValueError('Expected exactly the requested native selection trace')
    row = rows[0]
    if row['retrieval_status'] != 'retrieved' or not row['selected_passages']:
        raise RuntimeError('Native retrieval did not supply answer passages')
    history = request['history']
    if method in ('hipporag2', 'vector'):
        prepared = native.qa_inputs(method, row, history, mtrag_fallback=request['mtrag_fallback'])
        messages = prepared['generation_messages']
    else:
        passages = [{'id': p['id'], 'title': p.get('title', ''),
                     'text': ' '.join(p['text'].splitlines()) if method == 'raptor' else p['text']}
                    for p in row['selected_passages']]
        passages = [{**p, 'text': wire_messages([{'content': p['text']}])[0]['content']}
                    for p in passages]
        if method == 'raptor':
            messages = raptor_answer_messages(request['question'], [
                RetrievedPassage(p['id'], p['text']) for p in passages])
            messages[-1]['content'] = native.history_prefix(history) + messages[-1]['content']
        elif request.get('answer_variant') == 'selfrag_selection_qwen_answer':
            messages = [{'role': 'system', 'content': request['answer_system_prompt']},
                        {'role': 'user', 'content': native.history_prefix(history)
                         + 'Question: ' + request['question'] + '\n\nPassages:\n'
                         + json.dumps(passages, ensure_ascii=False)}]
        else:
            raise ValueError('Unsupported SelfRAG answer variant; do not substitute another model')
        prepared = {'generation_passages': passages, 'generation_messages': wire_messages(messages),
                    'answer_model': str(native.QWEN), 'answer_history': history,
                    'temperature': 0, 'seed': 0}
    generator = native.QwenBatch(native.QWEN)
    reply = generator.run({request['task_id']: messages}, native.BUDGETS)[request['task_id']]
    result = {**prepared, **native.clean_qwen(method, reply), 'task_id': request['task_id']}
    native.write_json(root / 'answer.json', result)
    if result['status'] != 'answered' or not result['answer']:
        raise RuntimeError('Native Qwen did not finish a nonempty answer; inspect answer.json')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        import traceback
        detail = traceback.format_exc()
        for name in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY'):
            key = os.environ.get(name)
            if key:
                detail = detail.replace(key, '********')
        if '--probe-dir' in sys.argv:
            root = Path(sys.argv[sys.argv.index('--probe-dir') + 1])
            (root / 'worker_error.json').write_text(json.dumps({
                'error_type': type(error).__name__,
                'status_code': getattr(error, 'status_code', None)}), encoding='utf-8')
        sys.stderr.write(detail)
        raise SystemExit(1)
