"""Selecting reports/turns must preserve prepared-state truth and recorded Q&A."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from Question_generation.B2.build_viewer import build_report, nav_attribution, SCRIPT
from Question_generation.B2.build_result_index import available_reports, build_index
from failure_classification.tests.test_b2_evidence_guided import prepared, source_row


class ResultViewerTests(unittest.TestCase):
    def test_sidebar_attribution_preserves_unknown_and_provisional_statuses(self):
        html = nav_attribution([{'diagnostics_partial': True, 'interview_protocol': 'stage_adaptive_v1',
            'final_attribution': {'supported_failures': ['E14', 'E7'], 'label_names': {'E7': 'Low Recall'},
                                 'label_scopes': {'E7': 'saved-experiment:1'}},
            'failure_type_coverage': {'E1': {'result': 'unknown'}, 'E4': {'result': 'unknown'}}}])
        self.assertIn('Final failure attribution', html)
        self.assertLess(html.index('>E7</span>'), html.index('>E14</span>'))
        self.assertIn('Partial review / 1 unknown / Includes provisional findings', html)
        self.assertIn('No label established', nav_attribution([{'final_attribution': {'supported_failures': []}}]))
        self.assertIn('Not assessed', nav_attribution([{'status': 'prepared'}]))
        self.assertNotIn('No failure', html)

    def test_prepared_inputs_are_viewable_without_inventing_questions_or_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'prepared'
            run.mkdir()
            (run / 'inputs.json').write_text(json.dumps([prepared()]), encoding='utf-8')
            source = root / 'data.json'
            source.write_text(json.dumps([source_row()]), encoding='utf-8')
            report = build_report(run, source)
            html = report.read_text(encoding='utf-8')
            self.assertIn('Prepared inputs only', html)
            self.assertIn('0 generated questions shown', html)
            self.assertIn('Questions and answers have not been generated yet.', html)
            self.assertIn('id="result-select"', html)
            self.assertIn('C11 · Turn 1', html)
            self.assertIn('selected>All conversations and turns', html)
            self.assertNotIn('<article class="probe"', html)
            self.assertFalse((run / 'conversations.json').exists())
            self.assertTrue((root / 'index.html').exists())

    def test_index_distinguishes_prepared_and_completed_and_opens_actual_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            completed = root / 'completed'
            staged = root / 'newer_prepared'
            completed.mkdir()
            staged.mkdir()
            (completed / 'viewer.html').write_text('Existing report', encoding='utf-8')
            (completed / 'conversations.json').write_text(json.dumps([
                {'conversation_id': 'c', 'failed_turns': [{'status': 'complete', 'turns': [{}, {}]}]}]), encoding='utf-8')
            (staged / 'viewer.html').write_text('Prepared', encoding='utf-8')
            (staged / 'inputs.json').write_text(json.dumps([{'conversation_id': 'c'}]), encoding='utf-8')
            reports = {r['name']: r for r in available_reports(root)}
            self.assertEqual(reports['completed']['questions'], 2)
            self.assertEqual(reports['newer_prepared']['questions'], 0)
            html = build_index(root).read_text(encoding='utf-8')
            self.assertIn('not run yet', html)
            self.assertIn('value="completed/viewer.html"', html)
            self.assertIn('selected>completed', html)
            self.assertIn('src="completed/viewer.html"', html)

    @unittest.skipUnless(shutil.which('node'), 'Node is needed to execute the filter script')
    def test_conversation_selector_filters_questions_and_keeps_prepared_turns_visible(self):
        harness = '''const vm=require('node:vm'), assert=require('node:assert/strict');
const controls=Object.fromEntries(['search','category','outcome','result-select','method-select','queue-select','result-position','prev-result','next-result','shown','empty','print','reset-filters'].map(id=>[id,{value:'',handlers:{},addEventListener(name,fn){this.handlers[name]=fn}}]));
function probe(category,outcome){return {dataset:{search:'sample question',category,outcome}}}
function card(result,probes,empty=false){return {dataset:{result},probes,querySelectorAll(){return probes},querySelector(){return empty?{}:null}}}
const cards=[card('result-1',[probe('claim_verification_questions','answered')]),card('result-2',[probe('missing_information_questions','abstained'),probe('claim_verification_questions','answered')]),card('result-3',[],true)];
cards[0].dataset.method='Raptor';cards[0].dataset.queue='unresolved';cards[1].dataset.method='Vector';cards[1].dataset.queue='established';cards[2].dataset.method='Raptor';cards[2].dataset.queue='prepared';
const groups=cards.map((c,i)=>({id:'conversation-'+i,querySelectorAll(){return [c]}}));
const links=Object.fromEntries(groups.map(g=>[g.id,{}]));
const document={querySelector(s){return s.startsWith('#')?controls[s.slice(1)]:links[s.split('"')[1]]},querySelectorAll(s){return s==='.conversation'?groups:[]}};
const ctx={document,navigator:{},window:{print(){}},setTimeout};vm.createContext(ctx);vm.runInContext(SCRIPT,ctx);
function count(n){assert.equal(controls.shown.textContent,n+' generated questions shown')}
count(3);assert.equal(cards[2].hidden,false);
controls['result-select'].value='result-2';vm.runInContext('filter()',ctx);count(2);assert.equal(cards[0].hidden,true);
controls.category.value='missing_information_questions';vm.runInContext('filter()',ctx);count(1);
controls.category.value='';controls['result-select'].value='result-3';vm.runInContext('filter()',ctx);count(0);assert.equal(cards[2].hidden,false);assert.equal(controls.empty.hidden,true);
controls.search.value='no match';vm.runInContext('filter()',ctx);assert.equal(controls.empty.hidden,false);
controls['reset-filters'].handlers.click();count(3);assert(cards.every(c=>!c.hidden));
controls['method-select'].value='Raptor';vm.runInContext('filter()',ctx);count(1);assert(cards[1].hidden);
controls['queue-select'].value='established';vm.runInContext('filter()',ctx);count(0);assert.equal(controls.empty.hidden,false);
controls['method-select'].value='Vector';vm.runInContext('filter()',ctx);count(2);assert.equal(cards[1].hidden,false);
controls['reset-filters'].handlers.click();controls['next-result'].handlers.click();assert.equal(controls['result-select'].value,'result-1');count(1);
controls['next-result'].handlers.click();assert.equal(controls['result-select'].value,'result-2');count(2);
controls['prev-result'].handlers.click();assert.equal(controls['result-select'].value,'result-1');count(1);
'''.replace('SCRIPT', json.dumps(SCRIPT))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'filter.cjs'
            path.write_text(harness, encoding='utf-8')
            result = subprocess.run(['node', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
