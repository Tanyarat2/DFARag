"""RAG-only selection, complete original evidence, and annotation-free publishing."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from tools.build_failure_data import (build, history_for, match_native, native_records,
                                      publish, retained_keys)
from tools.validate_failure_data import check_keys, validate


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


class FailureDataTests(unittest.TestCase):
    def test_every_reviewer_must_confirm_failure_without_exclusion_or_no_failure(self):
        good = {'failure_types': ['E9']}
        profiles = {name: {'keep': dict(good), 'excluded': dict(good), 'no_failure': dict(good),
                          'correct': dict(good), 'missing': dict(good), 'review_only': dict(good),
                          'special': dict(good), 'uncertain': dict(good)} for name in ('PS', 'KH', 'WN')}
        profiles['KH']['excluded'] = {'failure_types': ['excluded']}
        profiles['WN']['no_failure'] = {'failure_types': ['not_a_failure']}
        profiles['PS']['correct'] = {'failure_types': ['E9'], 'human_label': 'correct'}
        profiles['WN'].pop('missing')
        profiles['WN']['review_only'] = {'review_complete': True}
        profiles['KH']['special'] = {'failure_types': ['insufficient_evidence']}
        profiles['WN']['uncertain'] = {'failure_types': ['E9'], 'human_label': 'uncertain'}
        self.assertEqual(retained_keys(profiles), ({'keep'},
                         {'excluded', 'no_failure', 'correct', 'missing', 'review_only', 'special', 'uncertain'}))

    def test_history_excludes_current_and_future_messages(self):
        messages = [{'role': role, 'content': f'{turn}-{role}'}
                    for turn in range(1, 4) for role in ('user', 'assistant')]
        history, current = history_for(messages, 2)
        self.assertEqual(history, messages[:2])
        self.assertEqual(current, messages[2:4])
        self.assertEqual(history_for(messages, 1)[0], [])

    def test_exhausted_conversation_is_omitted_even_with_two_failure_votes(self):
        path = self.root / 'Annotate_result/Raptor/annotations_Raptor_KH.json'
        records = json.loads(path.read_text(encoding='utf-8'))
        records[1]['failure_types'] = ['excluded']
        records[2]['failure_types'] = ['E9']
        write(path, records)
        path = self.root / 'Annotate_result/Raptor/annotations_Raptor_PS.json'
        records = json.loads(path.read_text(encoding='utf-8'))
        records[2]['failure_types'] = ['not_a_failure']
        write(path, records)
        outputs, _ = build(self.root, minimum_failure_reviewers=2)
        self.assertEqual([row['turn'] for row in outputs['Raptor']], [2, 3])
        outputs, manifest = build(self.root, minimum_failure_reviewers=2, omit_exhausted_conversations=True)
        self.assertEqual(outputs, {})
        self.assertEqual(manifest['methods']['Raptor']['exhausted_conversations'], 1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.add_rag('Raptor')
        # Historical labels must never be used, even with identical IDs.
        write(self.root / 'Annotate_result/Raptor/annotations_Conversation_Raptor_PS.json',
              [{'id': 'case', 'turn': 2, 'failure_types': ['not_a_failure']}])
        write(self.root / 'judge_run/runs/Conversation_Raptor/input.json', [{'invalid': 'legacy'}])
        write(self.root / 'judge_run/runs/C_Raptor_q3_32b/input.json', [{'invalid': 'legacy'}])
        write(self.root / 'judge_run/runs/convos_raptor_q3_32b/input.json', [{'invalid': 'legacy'}])

    def add_rag(self, name):
        conversation, contexts, native, golds = [], [], [], []
        for turn in (1, 2, 3):
            history = deepcopy(conversation)
            question, answer = f'Q{turn}?', f'{name} A{turn}'
            conversation.extend([{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}])
            candidates = [{'id': f'{name}-{turn}-{i}', 'text': f'Evidence {turn} {i}' + chr(0x85),
                           'retrieval_rank': i + 1, 'retrieval_score': 1 / (i + 1),
                           'rerank_rank': 20 - i, 'rerank_score': i / 10} for i in range(20)]
            selected = list(reversed(candidates[-5:]))
            native.append({'task_id': f'case<::>{turn}', 'conversation_id': 'case',
                           'turn': turn, 'dataset_turn': turn, 'domain': 'cloud',
                           'raw_user_query': question, 'answer': answer, 'raw_answer': answer,
                           'candidates': candidates, 'selected_passages': selected,
                           'answer_history': history, 'retrieval_query': f'Rewritten {question}',
                           'retriever': name, 'reranker': {'model': 'reranker', 'revision': 'pinned'},
                           'status': 'answered', 'retrieval_status': 'retrieved',
                           'answer_model': 'model', 'seed': 42, 'prompt_sha256': 'recorded'})
            contexts.append([p['text'] for p in selected])
            golds.append(f'Gold {turn}')
        work = self.root / 'judge_run/runs' / name
        source = {'id': 'case', 'conversation': conversation, 'contexts': contexts,
                  'ground_truth_answers': golds, 'answerability': ['ANSWERABLE'] * 3,
                  'metadata': {'rag': name.lower(), 'dataset': 'cloud', 'turn_ids': ['1', '2', '3']}}
        write(work / 'input.json', [source])
        write(work / 'out.mtrag.json', [{'id': 'case', 'input': {k: v for k, v in source.items() if k != 'id'},
              'judge': {'model': 'judge', 'thresholds': {'mtrag': .7}},
              'evaluation': {'turn_evaluations': [
                  {'turn': turn, 'label': 'correct' if turn == 1 else 'incorrect',
                   'scores': {'conditioned_score': .9 if turn == 1 else .2, 'idk': 0}}
                  for turn in (1, 2, 3)]}}])
        for reviewer in ('PS', 'KH', 'WN'):
            records = [{'id': 'case', 'turn': turn, 'annotator': reviewer,
                        'failure_types': ['not_a_failure'] if turn == 3 and reviewer == 'KH' else ['E9'],
                        'notes': 'PRIVATE REVIEW NOTE', 'evidence': [{'quote': 'PRIVATE REVIEW QUOTE'}]}
                       for turn in (1, 2, 3)]
            write(self.root / 'Annotate_result' / name / f'annotations_{name}_{reviewer}.json', records)
        path = self.root / 'dataset/multi-turn3' / (name.lower() + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(chr(10).join(json.dumps(r, ensure_ascii=False) for r in native) + chr(10), encoding='utf-8')
        write(self.root / 'judge_run/gold_support.json', {'tasks': {
            f'case<::>{turn}': {'question': f'Q{turn}?', 'gold_answers': [f'Gold {turn}', f'Alternative {turn}'],
                              'documents': [{'id': f'gold-{turn}', 'text': f'Complete gold document {turn}'}]}
            for turn in (1, 2, 3)}})
        return source, native

    def test_rag_export_preserves_all_native_fields_and_omits_annotation_content(self):
        methods, manifest = build(self.root)
        self.assertEqual(set(methods), {'Raptor'})
        self.assertEqual([r['turn'] for r in methods['Raptor']], [2])
        row = methods['Raptor'][0]
        native, _ = native_records(self.root / 'dataset/multi-turn3/raptor.jsonl', self.root)
        original = native[('case', '2', 'case<::>2')][0][0]
        self.assertEqual(row['generation_trace']['turn'], original)
        self.assertEqual(row['history'], [{'role': 'user', 'content': 'Q1?'}, {'role': 'assistant', 'content': 'Raptor A1'}])
        self.assertEqual(row['conversation'][-1]['content'], 'Raptor A2')
        self.assertNotIn('Raptor A3', json.dumps(row['conversation']))
        self.assertEqual(len(row['retrieved_documents']), 20)
        self.assertEqual(row['retrieved_documents'][0]['id'], 'Raptor-2-0')
        self.assertEqual(row['reranked_documents'][0]['id'], 'Raptor-2-19')
        self.assertEqual(len(row['selected_passages']), 5)
        self.assertEqual(row['gold_answers'], ['Gold 2', 'Alternative 2'])
        self.assertEqual(row['gold_documents'][0]['text'], 'Complete gold document 2')
        self.assertEqual(manifest['dataset'], 'RAG')
        self.assertEqual(manifest['methods']['Raptor']['omitted_judge_turns'], 1)
        self.assertEqual(manifest['methods']['Raptor']['omitted_annotation_turns'], 1)
        self.assertFalse(any('Conversation_' in s['file'] or 'convos_' in s['file'] or 'C_Raptor' in s['file'] for s in manifest['sources']))
        check_keys(row)
        self.assertNotIn('PRIVATE REVIEW', json.dumps(row))

    def test_native_matching_rejects_wrong_backend_question_answer_domain_turn_and_context(self):
        index, _ = native_records(self.root / 'dataset/multi-turn3/raptor.jsonl', self.root)
        raw = index[('case', '2', 'case<::>2')][0][0]
        args = [index, 'case', 2, 'case<::>2', 'Q2?', 'Raptor A2',
                [p['text'] for p in raw['selected_passages']], 'raptor', 'cloud', 'raptor']
        self.assertEqual(match_native(*args)[0], raw)
        for position, value in [(1, 'other'), (2, 3), (3, 'case<::>3'), (4, 'Q?'),
                                (5, 'Different'), (6, ['Wrong']), (7, 'vector'), (8, 'fiqa')]:
            with self.subTest(position=position):
                changed = list(args);changed[position] = value
                with self.assertRaises(ValueError):match_native(*changed)

    def test_new_named_rag_is_discovered_and_unreviewed_rags_have_no_empty_file(self):
        self.add_rag('NextRAG')
        write(self.root / 'judge_run/runs/Vector/input.json', [{'id': 'unreviewed', 'metadata': {'rag': 'vector'}}])
        methods, manifest = build(self.root)
        self.assertEqual(set(methods), {'Raptor', 'NextRAG'})
        self.assertEqual(manifest['methods']['Vector']['retained_turns'], 0)
        self.assertEqual(methods['NextRAG'][0]['retrieved_documents'][0]['id'], 'NextRAG-2-0')
        with self.assertRaises(ValueError):build(self.root, methods=['Conversation_Raptor'])

    def test_publish_backs_up_the_old_snapshot_and_validates_new_sources(self):
        output = self.root / 'Failure_data'
        write(output / 'Raptor.json', [{'old': 'Conversation_'}])
        write(output / 'SelfRAG.json', [{'old': 'convos_'}])
        before = (output / 'Raptor.json').read_bytes()
        with self.assertRaises(ValueError):publish(self.root, output)
        publish(self.root, output, replace=True)
        self.assertEqual(validate(self.root, output), 1)
        self.assertFalse((output / 'SelfRAG.json').exists())
        backups = list((self.root / 'outputs/failure_data_backups').glob('*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / 'Raptor.json').read_bytes(), before)
        rows = json.loads((output / 'Raptor.json').read_text())
        rows[0]['generation_trace']['turn']['answer_model'] = 'tampered'
        write(output / 'Raptor.json', rows)
        with self.assertRaises(ValueError):validate(self.root, output)

    def test_annotation_fields_and_historical_manifests_are_rejected(self):
        with self.assertRaises(ValueError):check_keys({'generation_trace': {'notes': 'private'}})
        output = self.root / 'old'
        write(output / 'manifest.json', {'schema_version': 2, 'dataset': 'Conversation_'})
        with self.assertRaises(ValueError):validate(self.root, output)

    def test_rebuild_removes_stale_failures_when_every_review_now_excludes_them(self):
        output = self.root / 'Failure_data'
        publish(self.root, output)
        for path in (self.root / 'Annotate_result/Raptor').glob('annotations_Raptor_*.json'):
            records = json.loads(path.read_text())
            for record in records:
                record['failure_types'] = ['excluded']
            write(path, records)
        publish(self.root, output, replace=True)
        self.assertFalse((output / 'Raptor.json').exists())
        self.assertEqual(validate(self.root, output), 0)


if __name__ == '__main__':
    unittest.main()
