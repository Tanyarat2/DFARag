"""V3 interviews show one case at a time and retain saved attribution evidence."""
from functools import partial
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import build_opener, ProxyHandler
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError

from Question_generation.B2.interview_server import case_page, discover_runs, InterviewHandler


class PairedViewerTests(unittest.TestCase):
    def setup_run(self, root, live=False):
        folder = root / 'native16_v3_fair_example'
        folder.mkdir()
        selection = [{'query_id': f'query-{i}', 'source_method': 'Raptor_N',
                      'conversation_number': f'C{i}', 'original_turn': 3} for i in (1, 2)]
        inputs = [{'query_id': entry['query_id'], 'question': f'Original question {i}',
                   'original_rag_answer': f'Original answer {i}'} for i, entry in enumerate(selection, 1)]
        (folder/'inputs.json').write_text(json.dumps(inputs))
        (folder/'selection.json').write_text(json.dumps({'selection': selection}))
        (folder/'experiment_manifest.json').write_text(json.dumps({'arms': ['b1', 'b2']}))
        target = folder/'report' if live else folder
        target.mkdir(exist_ok=True)
        (target/'gold_metrics.json').write_text(json.dumps({'cases': [
            {'case': 1, 'gold': ['E14']}, {'case': 2, 'gold': ['E5']}]}))
        (folder/'completion.json').write_text(json.dumps({'status': 'incomplete'}))
        for arm, count in (('b1', 1), ('b2', 2)):
            for i in (1, 2):
                case_dir = folder/'arms'/arm/'cases'/f'case_{i:03d}'
                case_dir.mkdir(parents=True)
                (case_dir/'diagnostic_results.json').write_text(json.dumps([{
                    'query_id': f'query-{i}', 'status': 'complete', 'max_questions': 6,
                    'termination_reason': 'No useful factual target remains.',
                    'turns': [{'question': f'{arm} case {i} follow-up {n}', 'response': 'Saved follow-up answer',
                               'scope_checks': {'answer': {'status': 'not_found', 'reason': 'The original omitted this fact.'}},
                               'fresh_answer_check': {'status': 'found', 'reason': 'The fresh passage states this fact.'}}
                              for n in range(1, count + 1)]}]))
                if arm == 'b1' and i == 2:
                    continue
                (case_dir/'classification_result.json').write_text(json.dumps({'prediction': {'checks': [
                    {'code': 'E5', 'status': 'supported', 'reason': 'The original passages are off topic <unsafe>.',
                     'validated_citations': [{'ref': 'retrieved_1', 'quote': 'Exact saved evidence.'}]},
                    {'code': 'E4', 'status': 'unknown', 'reason': 'Index evidence is missing.'}]}}))
                (case_dir/'classification_input.json').write_text(json.dumps({'source_catalog': {
                    'retrieved_1': {'source': 'retrieved_candidates', 'text': 'Exact saved evidence. Full passage.'}}}))
        return folder

    def test_live_and_published_formats_preserve_selector_and_case_navigation(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                folder = self.setup_run(root, live)
                runs = {'default': ('V2', root/'old'), **discover_runs(root)}
                page = case_page(folder, 2, runs, folder.name)
                self.assertIn('<aside>', page)
                self.assertIn('aria-label="Choose an interview"', page)
                self.assertIn('Original question 2', page)
                self.assertNotIn('Original question 1', page)
                self.assertIn('b2 case 2 follow-up 2', page)
                self.assertNotIn('b1 case 2 follow-up', page)
                self.assertIn('B1 1/2 classified', page)
                self.assertIn('B2 2/2 classified', page)
                self.assertIn('2 follow-ups answered', page)
                self.assertIn('The original passages are off topic &lt;unsafe&gt;.', page)
                self.assertIn('Exact saved evidence.', page)
                self.assertIn('Full passage.', page)
                self.assertIn('Index evidence is missing.', page)
                self.assertIn('The original omitted this fact.', page)
                self.assertIn('The fresh passage states this fact.', page)
                self.assertIn('value="default"', page)
                self.assertIn(f'value="{folder.name}" selected', page)
                self.assertIn('case=1&amp;arm=b2', page)
                b1 = case_page(folder, 2, runs, folder.name, 'b1')
                self.assertIn('b1 case 2 follow-up 1', b1)
                self.assertNotIn('b2 case 2 follow-up', b1)
                self.assertIn('Not classified yet.', b1)
                self.assertIn('case=1&amp;arm=b1', b1)
                self.assertIn('1 follow-ups answered', b1)
                with self.assertRaises(IndexError): case_page(folder, 3, runs, folder.name)
                with self.assertRaises(ValueError): case_page(folder, 1, runs, folder.name, 'unknown')

    def test_running_server_discovers_new_v3_snapshot_without_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handler = partial(InterviewHandler, folder=root/'old', runs={'default': ('V2', root/'old')}, runs_dir=root)
            with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    folder = self.setup_run(root)
                    opener = build_opener(ProxyHandler({}))
                    address = f'http://127.0.0.1:{server.server_port}/?run={folder.name}&case=2'
                    with opener.open(address) as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn('b2 case 2 follow-up 2', response.read().decode())
                    with opener.open(address + '&arm=b1') as response:
                        self.assertIn('b1 case 2 follow-up 1', response.read().decode())
                    with self.assertRaises(HTTPError) as error:
                        opener.open(address + '&arm=bad')
                    self.assertEqual(error.exception.code, 404)
                finally:
                    server.shutdown()
                    thread.join()

    def test_published_v3_cases_retain_every_label_reason_and_citation(self):
        folder = Path(__file__).resolve().parents[2]/'result/question_generation/native16_v3_fair_20261212_r3'
        selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))['selection']
        from html import escape
        for arm in ('b1', 'b2'):
            for number in range(1, len(selection) + 1):
                with self.subTest(arm=arm, case=number):
                    page = case_page(folder, number, arm=arm)
                    self.assertEqual(page.count('<section id="q0">'), 1)
                    case_dir = folder/'arms'/arm/'cases'/f'case_{number:03d}'
                    records = json.loads((case_dir/'diagnostic_results.json').read_text(encoding='utf-8'))
                    self.assertIn(f'{len(records[0]["turns"])} follow-ups answered', page)
                    result_path = case_dir/'classification_result.json'
                    if not result_path.is_file():
                        self.assertIn('Not classified yet.', page)
                        continue
                    result = json.loads(result_path.read_text(encoding='utf-8'))
                    for check in result['prediction']['checks']:
                        self.assertIn(escape(check['reason']), page)
                        for citation in check.get('validated_citations', []):
                            self.assertIn(escape(citation['quote']), page)


if __name__ == '__main__': unittest.main()
