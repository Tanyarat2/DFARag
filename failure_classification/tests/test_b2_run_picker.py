"""All saved formats must be reachable from a local selector without changing result data."""
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from Question_generation.B2.build_result_index import available_reports, build_all_reports, build_index
from Question_generation.B2.run_picker import attach_run_picker, PICKER_SCRIPT, START
from .test_b2_evidence_guided import prepared


class RunOptions(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.options = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'select':
            self.active = attrs.get('id') == 'b2-run-select'
        if self.active and tag == 'option':
            self.options.append(attrs)
    def handle_endtag(self, tag):
        if tag == 'select':
            self.active = False


class RunPickerTests(unittest.TestCase):
    def test_refresh_includes_interviews_previews_and_inputs_without_inventing_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            completed, preview, prepared_run = [root / n for n in ['completed', 'preview & old', 'prepared']]
            for folder in (completed, preview, prepared_run):
                folder.mkdir()
            case = prepared()
            record = {**case, 'evidence_case': case, 'rag_answer': case['original_rag_answer'],
                      'status': 'complete', 'turns': [], 'answer_mode': 'reference_assisted_record_diagnostics'}
            (completed / 'conversations.json').write_text(json.dumps([
                {'conversation_id': 'c', 'answer_mode': record['answer_mode'], 'failed_turns': [record]}]), encoding='utf-8')
            old = {'query_id': 'HippoRag:c#1', 'question': 'Original question?', 'original_rag_answer': 'Original RAG answer.',
                   'conversation_history': [], 'questions': {'claim_verification_questions': ['Generated preview question?']},
                   'status': 'question_proposed'}
            (preview / 'preview_results.json').write_text(json.dumps([old]), encoding='utf-8')
            (preview / 'summary.json').write_text(json.dumps({'question_model': 'saved-model'}), encoding='utf-8')
            (prepared_run / 'inputs.json').write_text(json.dumps([dict(old, questions={})]), encoding='utf-8')
            data = {p: p.read_bytes() for p in root.rglob('*.json')}
            index = build_all_reports(root)
            self.assertTrue(index.exists())
            reports = {r['name']: r for r in available_reports(root)}
            self.assertEqual(set(reports), {'completed', 'preview & old', 'prepared'})
            self.assertEqual(reports['preview & old']['questions'], 1)
            self.assertEqual(reports['preview & old']['methods'], ['HippoRag'])
            self.assertEqual(reports['preview & old']['state'], 'Question preview · no answers')
            self.assertEqual(reports['prepared']['state'], 'Prepared · not run yet')
            for folder in (completed, preview, prepared_run):
                page = (folder / 'viewer.html').read_text(encoding='utf-8')
                parser = RunOptions()
                parser.feed(page)
                self.assertEqual(len(parser.options), 3)
                self.assertEqual(len([o for o in parser.options if 'selected' in o]), 1)
                self.assertIn('../preview%20%26%20old/viewer.html', {o['value'] for o in parser.options})
            page = (preview / 'viewer.html').read_text(encoding='utf-8')
            self.assertIn('Generated preview question?', page)
            self.assertIn('No follow-up answer was generated.', page)
            self.assertIn('saved-model', page)
            self.assertNotIn('Final failure attribution', page)
            self.assertIn('Questions and answers have not been generated yet.', (prepared_run / 'viewer.html').read_text(encoding='utf-8'))
            self.assertEqual(data, {p: p.read_bytes() for p in data})
            build_index(root)
            self.assertEqual((preview / 'viewer.html').read_text(encoding='utf-8').count(START), 1)

    def test_picker_escapes_labels_and_keeps_parent_index_links(self):
        reports = [{'name': '<unsafe>', 'path': '%3Cunsafe%3E/viewer.html', 'state': 'Prepared', 'questions': 0}]
        page = attach_run_picker('<html><body>Report</body></html>', reports, '<unsafe>')
        self.assertIn('&lt;unsafe&gt;', page)
        self.assertNotIn('<unsafe>', page)
        self.assertIn('href="../index.html"', page)
        self.assertIn('../%3Cunsafe%3E/viewer.html', page)
        self.assertEqual(attach_run_picker(page, reports, '<unsafe>').count(START), 1)

    @unittest.skipUnless(shutil.which('node'), 'Node is needed to verify local navigation')
    def test_browser_script_navigates_direct_reports_and_hides_duplicate_iframe_picker(self):
        script = '''const vm=require('node:vm'), assert=require('node:assert/strict');
function run(embedded){const header={hidden:false};let handler, destination;
const win={location:{assign(value){destination=value}}};win.self=win;win.top=embedded?{}:win;
const document={getElementById(id){return id==='b2-run-header'?header:{addEventListener(name,fn){handler=fn}}}};
const context={document,window:win};vm.createContext(context);vm.runInContext(SCRIPT,context);
if(embedded){assert.equal(header.hidden,true);assert.equal(handler,undefined)}
else{assert.equal(header.hidden,false);handler({target:{value:'../another/viewer.html'}});assert.equal(destination,'../another/viewer.html')}}
run(false);run(true);'''.replace('SCRIPT', json.dumps(PICKER_SCRIPT))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'picker.cjs'
            path.write_text(script, encoding='utf-8')
            result = subprocess.run(['node', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
