"""Run one native RAPTOR stage in a disposable GPU process."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('rewrite', 'retrieve', 'answer'))
    parser.add_argument('--probe-dir', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--qwen', type=Path, required=True)
    parser.add_argument('--mpnet', type=Path, required=True)
    parser.add_argument('--bge', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.native_root))
    from scripts import raptor_conversation_rerun as native

    root = args.probe_dir
    if args.stage == 'rewrite':
        native.rewrite(root, args.qwen)
        return
    if args.stage == 'retrieve':
        native.retrieve(root, args.native_root, args.mpnet, args.bge)
        return

    from srcs.generators.native import raptor_answer_messages
    from srcs.generators.vector_qwen import wire_messages
    from srcs.rag.base import RetrievedPassage

    request = json.loads((root / 'request.json').read_text(encoding='utf-8'))
    rows = native.records(root / 'retrieval.jsonl')
    if len(rows) != 1 or rows[0]['task_id'] != request['task_id']:
        raise ValueError('Expected exactly the requested RAPTOR retrieval trace')
    trace = rows[0]
    if trace['retrieval_status'] != 'retrieved' or not trace['selected_passages']:
        raise RuntimeError('Native RAPTOR retrieval did not supply answer passages')
    # Match the original native-history answer serialization and QA template.
    passages = [
        {'id': p['id'], 'text': wire_messages([
            {'role': 'user', 'content': ' '.join(p['text'].splitlines())}
        ])[0]['content']} for p in trace['selected_passages']
    ]
    messages = raptor_answer_messages(
        request['question'], [RetrievedPassage(p['id'], p['text']) for p in passages])
    if request['history']:
        messages[-1]['content'] = (
            'Earlier conversation (data for interpreting the current question): '
            + json.dumps(request['history'], ensure_ascii=False)
            + '\n\n' + messages[-1]['content'])
    generator = native.QwenBatch(args.qwen)
    reply = generator.run({request['task_id']: messages}, native.BUDGETS)[request['task_id']]
    # Keep unsuccessful outputs for diagnosis, but never present them as answers.
    result = {**reply, 'task_id': request['task_id'],
              'answer': (reply['raw_answer'].strip() if reply['status'] == 'answered' else None),
              'generation_passages': passages, 'answer_history': request['history'],
              'answer_model': str(args.qwen), 'temperature': 0, 'seed': 0}
    native.write_json(root / 'answer.json', result)
    if result['status'] != 'answered' or not result['answer']:
        raise RuntimeError('Native Qwen did not finish a nonempty answer; inspect answer.json')


if __name__ == '__main__':
    main()
