"""Restored question-generation entry points accept external project assets."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from failure_classification.questiongeneration import xie_method
from Question_generation.B2 import dynamic_followup_q


class QuestionGenerationEntrypointTests(unittest.TestCase):
    def test_b1_forwards_dataset_output_model_and_workbook_paths(self):
        args=['xie','--input','cases.json','--output-dir','out','--limit','3','--model','chosen',
              '--type-workbook','type.xlsx','--coverage-workbook','coverage.xlsx']
        with patch('sys.argv',args), patch.object(xie_method,'run_xie_method',return_value={}) as run,\
             contextlib.redirect_stdout(io.StringIO()):
            xie_method.main()
        self.assertEqual(run.call_args.kwargs, dict(input_path=Path('cases.json'),output_dir=Path('out'),
            limit=3,model='chosen',type_workbook=Path('type.xlsx'),coverage_workbook=Path('coverage.xlsx')))

    def test_b2_forwards_external_paths_and_custom_rag_adapter_without_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'input.json';source.write_text(json.dumps([{
                'query_id':'one','question':'Q?','original_rag_answer':'Original answer'}]))
            ask=lambda question:'Offline RAG response'
            diagnostic=SimpleNamespace(generate_text=lambda *args:'',review_question=lambda *args:None,
                                       model_settings={})
            args=['dynamic','--input',str(source),'--output-dir',str(root/'out'),'--limit','1',
                  '--model','chosen','--review-model','reviewer','--rag-adapter','custom_rag:ask_rag']
            with patch('sys.argv',args),patch.dict('os.environ',{'OPENAI_API_KEY':'synthetic-test-key'},clear=True),\
                 patch('openai.OpenAI'),\
                 patch('importlib.import_module',return_value=SimpleNamespace(ask_rag=ask)),\
                 patch.object(dynamic_followup_q,'DiagnosticModelRunner',return_value=diagnostic),\
                 patch.object(dynamic_followup_q,'run_dynamic_method') as run:
                dynamic_followup_q.main()
            self.assertEqual(run.call_args.kwargs['output_dir'],root/'out')
            self.assertEqual(run.call_args.kwargs['generation_model'],'chosen')
            self.assertEqual(run.call_args.kwargs['reviewer_model'],'reviewer')
            self.assertIs(run.call_args.args[2],ask)

    def test_legacy_b2_imports_forward_to_separated_implementation(self):
        from failure_classification.questiongeneration import dynamic_followup_q as legacy
        from failure_classification.questiongeneration import diagnostic_verification as legacy_verification
        from failure_classification.rag import dragonball_rag_adapter as legacy_adapter
        from Question_generation.B2 import diagnostic_verification, dragonball_rag_adapter
        self.assertIs(legacy, dynamic_followup_q)
        self.assertIs(legacy_verification, diagnostic_verification)
        self.assertIs(legacy_adapter, dragonball_rag_adapter)

    def test_b2_standalone_copy_exposes_cli_without_classifier(self):
        source = Path(dynamic_followup_q.__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='dfarag-b2-test-') as directory:
            root = Path(directory).resolve()
            self.assertEqual(root.parent, Path(tempfile.gettempdir()).resolve())
            shutil.copytree(source, root / 'Question_generation',
                            ignore=shutil.ignore_patterns('__pycache__'))
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, '-B', '-m', 'Question_generation.B2', '--help'],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--rag-adapter', result.stdout)
