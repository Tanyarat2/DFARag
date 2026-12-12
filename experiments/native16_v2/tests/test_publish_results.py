"""Verify result exports exclude private caches and keep honest run coverage."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('v2_publish', Path(__file__).parents[1] / 'publish_results.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class ResultExportTests(unittest.TestCase):
    def test_failed_driver_cannot_publish_running_as_final_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / 'experiment'
            (experiment / 'run').mkdir(parents=True)
            (experiment / 'completion.json').write_text('{"status":"running"}')
            (experiment / 'screen_exit_code.txt').write_text('1\n')
            with patch.object(publisher, 'REPOSITORY', root), contextlib.redirect_stdout(io.StringIO()):
                destination = publisher.publish(experiment)
            status = json.loads((destination / 'completion.json').read_text())
            self.assertEqual(status['status'], 'incomplete')
            self.assertFalse(status['complete'])
            self.assertEqual(status['runner_exit_code'], 1)

    def test_running_snapshot_uses_saved_probes_and_excludes_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / 'experiment'
            folder = experiment / 'run/cases/case_001'
            folder.mkdir(parents=True)
            (experiment / 'completion.json').write_text('{"status":"running"}')
            (experiment / 'run/summary.json').write_text('{"status":"prepared_not_run"}')
            (folder / 'diagnostic_results.json').write_text(json.dumps([
                {'status': 'in_progress', 'turns': [{'question': 'Question?', 'response': 'Answer.'}]}]))
            (experiment / 'run/.request_cache').mkdir()
            (experiment / 'run/.request_cache/private.json').write_text('{"private":"secret"}')
            (folder / 'answer.log').write_text('private process log')
            with patch.object(publisher, 'REPOSITORY', root), contextlib.redirect_stdout(io.StringIO()):
                destination = publisher.publish(experiment)
            summary = json.loads((destination / 'summary.json').read_text())
            self.assertEqual(summary['status'], 'running')
            self.assertEqual(summary['completed_probes'], 1)
            self.assertEqual(summary['completed_cases'], 0)
            self.assertFalse((destination / '.request_cache').exists())
            self.assertFalse((destination / 'cases/case_001/answer.log').exists())

    def test_inherited_credential_in_allowlisted_output_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / 'experiment'
            (experiment / 'run').mkdir(parents=True)
            (experiment / 'completion.json').write_text('{"status":"incomplete"}')
            (experiment / 'run/inputs.json').write_text('["unit-test-private-key"]')
            with patch.object(publisher, 'REPOSITORY', root), patch.dict(os.environ, OPENROUTER_API_KEY='unit-test-private-key'):
                with self.assertRaisesRegex(ValueError, 'Credential in export'):
                    publisher.publish(experiment)


if __name__ == '__main__':
    unittest.main()
