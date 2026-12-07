"""One live UI serves native and newly added RAGs without crossing datasets."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import ProxyHandler, Request, build_opener

from annotation_server import make_handler
from make_result_review import annotation_version
from run_catalog import dataset_for_run, runs_for_dataset


class RagNavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs, self.results = self.root / 'runs', self.root / 'results'
        self.runs.mkdir()
        self.results.mkdir()
        self.add_run('Raptor')
        handler = make_handler(self.runs, self.results)
        handler.log_message = lambda *args: None
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.opener = build_opener(ProxyHandler({}))

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def add_run(self, name):
        work = self.runs / name
        work.mkdir()
        record = {'id': 'case', 'conversation': [{'role': 'user', 'content': 'Q?'},
                  {'role': 'assistant', 'content': name + ' answer'}],
                  'ground_truth_answers': ['Gold'], 'contexts': [['Evidence']],
                  'answerability': ['ANSWERABLE'],
                  'metadata': {'rag': name.lower(), 'dataset': 'cloud', 'turn_ids': ['1']}}
        (work / 'input.json').write_text(json.dumps([record]))
        output = [{'id': 'case', 'input': {k: v for k, v in record.items() if k != 'id'},
                   'evaluation': {'turn_evaluations': [{'turn': 1, 'label': 'incorrect',
                                  'scores': {'conditioned_score': .4}}]}}]
        (work / 'out.mtrag.json').write_text(json.dumps(output))
        folder = self.results / name
        folder.mkdir()
        for annotator in ('PS', 'KH', 'WN'):
            (folder / f'annotations_{name}_{annotator}.json').write_text(json.dumps([
                {'id': 'case', 'turn': 1, 'annotator': annotator, 'failure_types': ['E4']}]))

    def get(self, path, payload=None):
        headers = {'Accept-Encoding': 'gzip'}
        if payload is not None:
            headers['Content-Type'] = 'application/json'
        request = Request(f'http://127.0.0.1:{self.server.server_port}' + path,
                          headers=headers, data=None if payload is None else json.dumps(payload).encode())
        with self.opener.open(request, timeout=10) as response:
            body = response.read()
            if response.headers.get('Content-Encoding') == 'gzip':
                body = gzip.decompress(body)
            return json.loads(body) if 'application/json' in response.headers['Content-Type'] else body.decode()

    def test_default_rag_navigation_connects_annotation_overview_results_and_back(self):
        page = self.get('/run/Raptor')
        self.assertIn("href='/review?dataset=RAG&amp;method=Raptor'", page)
        self.assertIn("href='/results?dataset=RAG&amp;method=Raptor'", page)
        snapshot = self.get('/api/review/annotations')
        self.assertEqual(snapshot['dataset'], 'RAG')
        self.assertEqual({row['method'] for row in snapshot['rows']}, {'Raptor'})
        review = self.get('/review')
        self.assertIn('"run": "Raptor"', review)
        self.assertIn('Open annotation', review)
        result = self.get('/api/results')
        self.assertEqual(result['dataset'], 'RAG')
        self.assertEqual(result['methods']['Raptor']['profile_counts'], {'PS': 1, 'KH': 1, 'WN': 1})
        self.assertIn("$('dataset').value=\"RAG\";", self.get('/results'))
        self.assertIn("$('dataset').value=\"C_\";", self.get('/results?dataset=C_'))
        self.assertEqual(self.get('/api/results?dataset=C_')['dataset'], 'C_')

    def test_future_named_rags_appear_without_restart_and_backups_stay_hidden(self):
        self.assertEqual(set(self.get('/api/results')['methods']), {'Raptor'})
        for name in ('NextRAG', 'NewBackend'):
            self.add_run(name)
        for name in ('Raptor_backup_20261207', '_old_Raptor'):
            shutil.copytree(self.runs / 'Raptor', self.runs / name)
        expected = {'Raptor', 'NextRAG', 'NewBackend'}
        self.assertEqual(set(runs_for_dataset('RAG', self.runs)), expected)
        self.assertEqual(set(self.get('/api/results')['methods']), expected)
        snapshot = self.get('/api/review/annotations')
        self.assertEqual({row['method'] for row in snapshot['rows']}, expected)
        picker = self.get('/')
        for name in expected:
            self.assertIn(f"href='/run/{name}'", picker)
        self.assertNotIn('Raptor_backup_20261207', picker)
        self.assertNotIn('_old_Raptor', picker)
        self.assertIn("href='/review?dataset=RAG&amp;method=NextRAG'", self.get('/run/NextRAG'))

    def test_review_save_targets_the_named_rag_export(self):
        self.add_run('NextRAG')
        original = (self.results / 'Raptor/annotations_Raptor_PS.json').read_bytes()
        detail = self.get('/api/review/turn?method=NextRAG&id=case&turn=1')['row']
        response = self.get('/api/review/NextRAG/PS', {
            'id': 'case', 'turn': 1, 'changes': {'failure_types': ['E9']},
            'expected_version': annotation_version(detail['annotations']['PS'])})
        self.assertTrue(response['saved'])
        saved = json.loads((self.results / 'NextRAG/annotations_NextRAG_PS.json').read_text())
        self.assertEqual(saved[0]['failure_types'], ['E9'])
        self.assertEqual((self.results / 'Raptor/annotations_Raptor_PS.json').read_bytes(), original)
        self.assertFalse((self.results / 'NextRAG/annotations_C_NextRAG_q3_32b_PS.json').exists())

    def test_historical_run_navigation_preserves_dataset(self):
        for run, dataset in [('C_Raptor_q3_32b', 'C_'), ('convos_raptor_q3_32b', 'convos_'),
                             ('Conversation_Raptor', 'Conversation_')]:
            self.assertEqual(dataset_for_run(run), dataset)


class MaintenanceCommandTests(unittest.TestCase):
    def test_all_consolidated_commands_offer_help_from_another_directory(self):
        root = Path(__file__).resolve().parents[1]
        for command in ('review', 'build-failures', 'validate-failures', 'export-raptor-failures',
                        'import-first-turn', 'merge-conversations'):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as cwd:
                result = subprocess.run([sys.executable, '-B', str(root / 'manage.py'), command, '--help'],
                                        cwd=cwd, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)
