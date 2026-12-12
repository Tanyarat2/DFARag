"""V3 paired reports remain reachable through the existing interview selector."""
from functools import partial
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import build_opener, ProxyHandler
from http.server import ThreadingHTTPServer

from Question_generation.B2.interview_server import case_page, discover_runs, InterviewHandler


class PairedViewerTests(unittest.TestCase):
    def setup_run(self, root, live=False):
        folder = root / 'native16_v3_fair_example'
        folder.mkdir()
        (folder/'inputs.json').write_text('[]')
        (folder/'selection.json').write_text(json.dumps({'selection': [{}, {}]}))
        (folder/'experiment_manifest.json').write_text(json.dumps({'arms': ['b1', 'b2']}))
        target = folder/'report' if live else folder
        target.mkdir(exist_ok=True)
        (target/'index.html').write_text('<html><h1>V3 paired report</h1><section id="case-2">B1 / B2 evidence</section></html>')
        return folder

    def test_live_and_published_formats_preserve_selector_and_case_navigation(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                folder = self.setup_run(root, live)
                runs = {'default': ('V2', root/'old'), **discover_runs(root)}
                page = case_page(folder, 2, runs, folder.name)
                self.assertIn('V3 paired report', page)
                self.assertIn('B1 / B2 evidence', page)
                self.assertIn('href="#case-2"', page)
                self.assertIn('value="default"', page)
                self.assertIn(f'value="{folder.name}" selected', page)
                with self.assertRaises(IndexError): case_page(folder, 3, runs, folder.name)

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
                    with opener.open(f'http://127.0.0.1:{server.server_port}/?run={folder.name}&case=2') as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn('V3 paired report', response.read().decode())
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == '__main__': unittest.main()
