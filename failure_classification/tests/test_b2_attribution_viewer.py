"""Report explanations must reflect saved decisions and distinguish shared evidence from causal use."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from Question_generation.B2.viewer_attribution import related_probes, render_explanation, status_reason
from Question_generation.B2.build_result_index import build_index


def example():
    quote = 'The original answer reports costs of nine.'
    return {'turns': [{'question': 'Do selected passages support the cost claim?', 'response': 'No.',
                      'evidence_scope': 'answer_support',
                      'rag_trace': {'scoped_records': [{'chunk_id': 'original_answer:original_answer',
                          'original_chunk_id': 'original_answer', 'source': 'original_answer', 'text': quote}],
                          'answer_evidence': [{'chunk_id': 'original_answer:original_answer', 'quote': quote}]},
                      'evidence_verification': {'status': 'supported', 'reason': 'The selected value conflicts with the original claim.'}}],
            'final_attribution': {'attribution_status': 'partially_established', 'primary_failure': None,
                'primary_assessment': {'reason': 'Original retrieval is missing, so the upstream cause is unresolved.'},
                'supported_failures': ['E10'], 'label_names': {'E10': 'Fabricated Content'},
                'label_assessments': {'E10': {'key_points': ['The cost claim lacks selected support.']}},
                'label_evidence': {'E10': [{'source': 'original_rag_answer', 'item_id': None, 'quote': quote,
                                            'observation': 'Original assertion'}]},
                'missing_evidence': ['Original retrieval candidates']}}


class AttributionViewerTests(unittest.TestCase):
    def test_partial_status_explains_unresolved_primary_without_erasing_supported_labels(self):
        case = example()
        self.assertIn('no main cause was accepted', status_reason(case['final_attribution']))
        html = render_explanation(case, 'result-1')
        self.assertIn('Why this attribution?', html)
        self.assertIn('The cost claim lacks selected support.', html)
        self.assertIn('Original retrieval is missing', html)
        self.assertIn('result-1-probe-1', html)
        self.assertIn('shared original evidence', html)
        self.assertIn('does not prove that a question caused', html)

    def test_related_probe_requires_matching_original_source_and_exact_span(self):
        case = example()
        self.assertEqual(related_probes(case, 'E10'), [(1, 'shared original evidence')])
        wrong_source = copy.deepcopy(case)
        wrong_source['turns'][0]['rag_trace']['scoped_records'][0]['source'] = 'selected_context'
        self.assertEqual(related_probes(wrong_source, 'E10'), [])
        different_text = copy.deepcopy(case)
        different_text['final_attribution']['label_evidence']['E10'][0]['quote'] = 'A completely different original assertion.'
        self.assertEqual(related_probes(different_text, 'E10'), [])

    def test_explicit_classifier_probe_citation_is_distinguished_from_shared_span(self):
        case = example()
        case['final_attribution']['label_evidence']['E10'] = [{'source': 'probe_observations', 'item_id': 'probe_1'}]
        self.assertEqual(related_probes(case, 'E10'), [(1, 'cited probe')])

    def test_explanation_does_not_modify_predictions_and_escapes_saved_text(self):
        case = example()
        case['final_attribution']['primary_assessment']['reason'] = '<script>unsafe</script>'
        before = copy.deepcopy(case)
        html = render_explanation(case, 'result-1')
        self.assertEqual(case, before)
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)

    @unittest.skipUnless(shutil.which('node'), 'Node is needed for the selector script')
    def test_index_method_filter_selects_only_runs_for_that_method(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            html = build_index(root).read_text(encoding='utf-8')
            script = html.split('<script>', 1)[1].split('</script>', 1)[0]
            harness = '''const vm=require('node:vm'),assert=require('node:assert/strict');
const options=[{value:'r/viewer.html',dataset:{methods:'Raptor',info:'Raptor result'}},{value:'v/viewer.html',dataset:{methods:'Vector',info:'Vector result'}}];
const select={options,value:options[0].value,addEventListener(){}};Object.defineProperty(select,'selectedOptions',{get(){return options.filter(o=>o.value===this.value)}});
const method={value:'',addEventListener(){}},frame={},link={},info={};const elements={'#run-select':select,'#method-select':method,'#report':frame,'#open-report':link,'#info':info};
const ctx={document:{querySelector(s){return elements[s]}}};vm.createContext(ctx);vm.runInContext(SCRIPT,ctx);
assert.equal(frame.src,'r/viewer.html');method.value='Vector';vm.runInContext('filterRuns()',ctx);assert.equal(frame.src,'v/viewer.html');assert(options[0].disabled);assert.equal(info.textContent,'Vector result');
method.value='SelfRag';vm.runInContext('filterRuns()',ctx);assert.equal(frame.src,'about:blank');assert.equal(link.hidden,true);
'''.replace('SCRIPT', json.dumps(script))
            path = root / 'check.cjs'
            path.write_text(harness, encoding='utf-8')
            result = subprocess.run(['node', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
