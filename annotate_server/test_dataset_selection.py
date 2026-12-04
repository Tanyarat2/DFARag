"""Review reads, agreement sources and writes must all use the selected dataset."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from annotation_server import make_handler
from annotation_store import AnnotationStore
from make_result_review import ANNOTATORS, CONVERSATION_RUNS, LEGACY_RUNS, RUNS, runs_for_dataset


CID = '251e29286cef45d899d7889e94ae25d5'

BROWSER_CHECKS = r'''<!doctype html><meta charset="utf-8">
<style>body{margin:0}iframe{width:100%;height:1800px;border:0}</style>
<pre id="test-result"></pre><iframe id="page"></iframe><script>
(async()=>{
 const report=document.getElementById('test-result'),frame=document.getElementById('page');
 const assert=(ok,message)=>{if(!ok)throw Error(message);};
 const waitFor=async(test,message)=>{for(let i=0;i<150;i++){if(test())return;await new Promise(resolve=>setTimeout(resolve,80));}throw Error(message);};
 const open=url=>new Promise(resolve=>{frame.onload=resolve;frame.src=url;});
 const doc=()=>frame.contentDocument;
 const progress=method=>doc().querySelector('[data-first-incorrect-method="'+method+'"] .first-incorrect-count')?.textContent;
 const choose=(id,value)=>{const node=doc().getElementById(id);node.value=value;node.dispatchEvent(new frame.contentWindow.Event('change'));};
 try{
  await open('/review?dataset=C_');
  assert(doc().getElementById('dataset').value==='C_','Review starts on C_');
  assert(doc().getElementById('scope').value==='first'&&doc().getElementById('coverage').value==='any','Default queue uses one shared incorrect turn per conversation');
  assert(doc().querySelectorAll('.queue-item').length===4,'Each RAG conversation appears only once');
  assert(doc().getElementById('overview-summary').textContent.includes('8 conversations / 16 turns'),'Dataset size is separate from labelled totals');
  assert(doc().querySelectorAll('.first-incorrect-method').length===4&&progress('Raptor')==='1 / 1','Each RAG has one tracker for conversations completed by all three annotators');
  choose('method','Raptor');assert(progress('Raptor')==='1 / 1'&&doc().querySelectorAll('.first-incorrect-method').length===1,'Tracker follows the selected method');
  assert(doc().getElementById('first-incorrect-summary').textContent.includes('1 with an incorrect turn / 2 conversations'),'First-incorrect conversations are distinguished from all conversations');
  choose('coverage','none');assert(progress('Raptor')==='1 / 1','Coverage filters do not change completion totals');
  const progressSearch=doc().getElementById('search');progressSearch.value='no matching question';progressSearch.dispatchEvent(new frame.contentWindow.Event('input'));
  assert(progress('Raptor')==='1 / 1','Search does not change completion totals');
  progressSearch.value='';progressSearch.dispatchEvent(new frame.contentWindow.Event('input'));choose('method','');choose('coverage','any');choose('scope','everything');
  assert(doc().querySelectorAll('.queue-item').length===16,'Full turn history is still available explicitly');
  const secondTurn=[...doc().querySelectorAll('.queue-item')].find(button=>button.querySelector('.queue-method').textContent==='Vector'&&button.textContent.includes('Turn 2'));
  assert(secondTurn,'Unlabelled later turn is available');secondTurn.click();
  assert(!doc().querySelector('.inline-editor input:checked'),'First-turn labels are not copied onto later turns');
  assert(doc().querySelector('.answer .prose').textContent==='C_ answer 2','Later-turn evidence is displayed');
  choose('method','HippoRag');choose('scope','annotated');choose('coverage','all');
  const search=doc().getElementById('search');search.value='C14';search.dispatchEvent(new frame.contentWindow.Event('input'));
  await new Promise(resolve=>{frame.onload=resolve;choose('dataset','convos_');});
  assert(doc().getElementById('dataset').value==='convos_','Dataset dropdown navigates to convos_');
  assert(doc().getElementById('method').value==='HippoRag'&&doc().getElementById('search').value==='C14','Filters survive a dataset switch');
  assert(doc().querySelector('.answer .prose').textContent==='convos_ answer','Review evidence switches datasets');
  const notes=doc().querySelector('textarea[aria-label="PS notes"]');notes.value='Legacy browser note';notes.dispatchEvent(new frame.contentWindow.Event('input'));
  choose('dataset','C_');
  assert(doc().getElementById('dataset').value==='convos_','Pending autosave prevents switching to a different dataset');
  notes.dispatchEvent(new frame.contentWindow.Event('blur'));
  await waitFor(()=>doc().querySelector('.inline-feedback').textContent==='Saved','Legacy autosave did not finish');
  const old=await (await fetch('/api/review/turn?method=HippoRag&id=251e29286cef45d899d7889e94ae25d5&turn=1&dataset=convos_')).json();
  const current=await (await fetch('/api/review/turn?method=HippoRag&id=251e29286cef45d899d7889e94ae25d5&turn=1&dataset=C_')).json();
  assert(old.row.annotations.PS.notes==='Legacy browser note'&&!current.row.annotations.PS.notes,'Autosave writes only the selected dataset');
  const outcome=doc().querySelector('.inline-editor[data-annotator="PS"] select');outcome.value='clear';outcome.dispatchEvent(new frame.contentWindow.Event('change'));
  await waitFor(()=>progress('HippoRag')==='0 / 1','A conversation must become incomplete when one of the three decisions is cleared');
  const cleared=await (await fetch('/api/review/turn?method=HippoRag&id=251e29286cef45d899d7889e94ae25d5&turn=1&dataset=convos_')).json();
  assert(cleared.row.annotations.KH.failure_types.includes('E9')&&cleared.row.annotations.WN.failure_types.includes('E9'),'Two completed annotators are insufficient to complete a conversation');
  const restored=await fetch('/api/review/HippoRag/PS?dataset=convos_',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:cleared.row.id,turn:1,expected_version:cleared.row.annotation_versions.PS,changes:{failure_types:['E9'],failure_type:'E9'}})});
  assert(restored.ok,'Restore the fixture decision');
  await waitFor(()=>progress('HippoRag')==='1 / 1','The conversation becomes complete after the third decision is restored');
  const resultsLink=doc().getElementById('review-link').href;
  assert(new URL(resultsLink).searchParams.get('dataset')==='convos_','Results link retains the dataset');
  await open(resultsLink);
  const psLabel=()=>doc().querySelector('.comparison tbody tr td:nth-child(3) .tag')?.textContent;
  await waitFor(()=>psLabel()==='E9','Convos exported agreement did not load');
  choose('dataset','C_');
  await waitFor(()=>psLabel()==='E4','C exported agreement did not load');
  choose('source','live');
  await waitFor(()=>psLabel()==='E5','C live agreement did not load');
  choose('dataset','convos_');choose('dataset','C_');choose('dataset','convos_');
  await waitFor(()=>psLabel()==='E6','Rapid switching displayed a stale dataset');
  assert(new URL(frame.contentWindow.location.href).searchParams.get('dataset')==='convos_','URL retains the dataset');
  assert(new URL(doc().getElementById('review-link').href).searchParams.get('dataset')==='convos_','Overview link retains the dataset');
  assert(doc().documentElement.scrollWidth<=frame.contentWindow.innerWidth,'No horizontal page overflow');
  await fetch('/test-break-live',{method:'POST'});doc().getElementById('refresh').click();
  await waitFor(()=>doc().querySelector('.notice')?.textContent.includes('Agreement is unavailable'),'Unreadable historical live saves did not show a method-specific error');
  assert(!doc().querySelector('.stats'),'Unreadable profiles must not appear as healthy zero agreement');
  choose('method','Vector');assert(psLabel()==='E6','Other methods remain available');
  choose('dataset','Conversation_');
  await waitFor(()=>psLabel()==='E13','Conversation live saves did not load');
  assert([...doc().getElementById('method').options].map(option=>option.value).join(',')==='HippoRag,Raptor','Only the available Conversation RAGs are selectable');
  await open(doc().getElementById('review-link').href);
  assert(doc().getElementById('dataset').value==='Conversation_','Conversation review is available');
  assert(doc().getElementById('scope').value==='first'&&doc().getElementById('coverage').value==='any','Conversation review defaults to one shared incorrect turn');
  assert(doc().querySelectorAll('.queue-item').length===2,'Only one active turn is shown for each Conversation RAG');
  choose('scope','everything');assert(doc().querySelectorAll('.queue-item').length===8,'Both Conversation RAGs retain their full turn history');
  assert(![...doc().getElementById('method').options].some(option=>option.value==='Vector'||option.value==='SelfRAG'),'Unavailable RAGs are not offered in Conversation review');
  report.dataset.status='pass';report.textContent='PASS';
 }catch(error){report.dataset.status='fail';report.textContent=error.stack;}
})();
</script>'''


def prepare(root):
    results, runs = root / 'results', root / 'runs'
    results.mkdir(); runs.mkdir()
    for dataset, mapping, export_code, live_code in (
            ('C_', RUNS, 'E4', 'E5'), ('convos_', LEGACY_RUNS, 'E9', 'E6'),
            ('Conversation_', CONVERSATION_RUNS, 'E12', 'E13')):
        for method, run in mapping.items():
            folder = runs / run
            folder.mkdir()
            conversation = [{'role': 'user', 'content': 'Shared question'},
                            {'role': 'assistant', 'content': dataset + ' answer'},
                            {'role': 'user', 'content': 'Second question'},
                            {'role': 'assistant', 'content': dataset + ' answer 2'},
                            {'role': 'user', 'content': 'Third question'},
                            {'role': 'assistant', 'content': dataset + ' answer 3'}]
            (folder / 'input.json').write_text(json.dumps([
                {'id': CID, 'conversation': conversation, 'metadata': {'collection': 'dataset-test'}},
                {'id': '34ac6bedd4b35167cc59e289893e206a',
                 'conversation': [{'role': 'user', 'content': 'Unjudged question'},
                                  {'role': 'assistant', 'content': 'Unjudged answer'}],
                 'metadata': {'collection': 'dataset-test'}}]))
            (folder / 'out.mtrag.json').write_text(json.dumps([
                {'id': CID, 'evaluation': {'turn_evaluations': [
                    {'turn': turn, 'label': label, 'scores': {'conditioned_score': score}}
                    for turn, label, score in [(1, 'incorrect', .2), (2, 'correct', .9), (3, 'incorrect', .3)]]}}]))
            (results / method).mkdir(exist_ok=True)
            for name in ANNOTATORS:
                record = {'id': CID, 'turn': 1, 'annotator': name, 'failure_types': [export_code]}
                (results / method / f'annotations_{run}_{name}.json').write_text(json.dumps([record]))
                AnnotationStore(runs).patch(run, name, {CID + '#1': {'failure_types': [live_code]}}, {CID + '#1'})
    return results, runs


class DatasetSelectionTests(unittest.TestCase):
    def test_browser_dataset_dropdowns_and_autosave_on_desktop_and_mobile(self):
        browser = next((path for path in [shutil.which('chromium'),
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe']
            if path and Path(path).is_file()), None)
        if not browser:
            self.skipTest('No browser installed')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results, runs = prepare(root)
            parent = make_handler(runs, results)

            class Handler(parent):
                def do_GET(self):
                    if self.path == '/dataset-test':
                        self.respond(200, BROWSER_CHECKS)
                    else:
                        super().do_GET()

                def log_message(self, *args):
                    pass

                def do_POST(self):
                    if self.path == '/test-break-live':
                        (runs / LEGACY_RUNS['HippoRag'] / 'annotations' / 'PS.json').write_text('{invalid json')
                        self.respond_json(200, {'ok': True})
                    else:
                        super().do_POST()

            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            originals = {path: path.read_bytes() for path in results.glob('*/annotations_C_*.json')}
            live_path = runs / LEGACY_RUNS['HippoRag'] / 'annotations' / 'PS.json'
            live_original = live_path.read_bytes()
            try:
                for width in (1440, 600):
                    live_path.write_bytes(live_original)
                    # Restore the fixture between independent browser sessions.
                    for method, run in LEGACY_RUNS.items():
                        path = results / method / f'annotations_{run}_PS.json'
                        row = json.loads(path.read_text())[0]
                        row.pop('notes', None)
                        path.write_text(json.dumps([row]))
                    response = subprocess.run([browser, '--headless', '--disable-gpu',
                        '--no-first-run', '--no-default-browser-check', '--disable-extensions',
                        '--disable-background-networking', '--disable-sync',
                        '--user-data-dir=' + str(root / f'profile-{width}'),
                        f'--window-size={width},1100', '--timeout=25000', '--virtual-time-budget=16000',
                        '--dump-dom', f'http://127.0.0.1:{server.server_port}/dataset-test'],
                        capture_output=True, encoding='utf-8', errors='replace', timeout=45)
                    report = response.stdout.split('<pre id="test-result"', 1)[-1].split('</pre>', 1)[0]
                    self.assertIn('data-status="pass"', report,
                                  f'Width {width}: {report[-1800:]} {response.stderr[-500:]}')
                    self.assertTrue(all(path.read_bytes() == raw for path, raw in originals.items()))
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_http_switching_and_writes_do_not_cross_datasets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results, runs = prepare(root)
            handler = make_handler(runs, results)
            handler.log_message = lambda *args: None
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            base = f'http://127.0.0.1:{server.server_port}'

            def request(path, body=None):
                req = urllib.request.Request(base + path, headers={'Content-Type': 'application/json'},
                    data=json.dumps(body).encode() if body is not None else None)
                try:
                    response = opener.open(req, timeout=20)
                except urllib.error.HTTPError as exc:
                    response = exc
                with response:
                    text = response.read().decode('utf-8')
                    return response.status, json.loads(text) if 'application/json' in response.headers['Content-Type'] else text

            try:
                for dataset, export_code, live_code in [('C_', 'E4', 'E5'), ('convos_', 'E9', 'E6'),
                                                         ('Conversation_', 'E12', 'E13')]:
                    method = 'HippoRag' if dataset == 'Conversation_' else 'Vector'
                    method_count = len(runs_for_dataset(dataset))
                    status, snapshot = request('/api/review/annotations?dataset=' + dataset)
                    self.assertEqual(status, 200)
                    self.assertEqual(snapshot['dataset'], dataset)
                    self.assertEqual(len(snapshot['rows']), method_count * 4)
                    self.assertEqual(snapshot['overview']['annotated_turns'], method_count)
                    later = [r for r in snapshot['rows'] if r['turn'] > 1]
                    self.assertEqual(len(later), method_count * 2)
                    self.assertTrue(all(r['labelled_count'] == 0 and not any(r['annotations'].values()) for r in later))
                    self.assertEqual(sum(r['judge_label'] is None for r in snapshot['rows']), method_count)
                    self.assertEqual({s['run'] for s in snapshot['sources']}, set(runs_for_dataset(dataset).values()))
                    row = next(r for r in snapshot['rows'] if r['method'] == method)
                    self.assertEqual(row['annotations']['WN']['failure_types'], [export_code])
                    status, detail = request('/api/review/turn?method=' + method + '&id=' + CID + '&turn=1&dataset=' + dataset)
                    self.assertEqual(status, 200)
                    self.assertEqual(detail['row']['answer'], dataset + ' answer')
                    for source, code in [('exports', export_code), ('live', live_code)]:
                        _, data = request('/api/results?dataset=' + dataset + '&source=' + source)
                        self.assertEqual(data['dataset'], dataset)
                        self.assertEqual(data['methods'][method]['run'], runs_for_dataset(dataset)[method])
                        self.assertEqual(data['methods'][method]['rows'][0]['decisions']['WN']['labels'], [code])
                    status, page = request('/review?dataset=' + dataset)
                    self.assertEqual(status, 200)
                    self.assertIn('id="dataset"', page)
                c_export = results / 'Vector' / f'annotations_{RUNS["Vector"]}_WN.json'
                c_before = c_export.read_bytes()
                _, old_snapshot = request('/api/review/annotations?dataset=convos_')
                row = next(r for r in old_snapshot['rows'] if r['method'] == 'Vector')
                update = {'id': CID, 'turn': 1, 'changes': {'failure_types': ['E12']},
                          'expected_version': row['annotation_versions']['WN']}
                self.assertEqual(request('/api/review/Vector/WN?dataset=convos_', update)[0], 200)
                self.assertEqual(c_export.read_bytes(), c_before)
                other_files = [results / 'HippoRag' / f'annotations_{mapping["HippoRag"]}_WN.json'
                               for mapping in (RUNS, LEGACY_RUNS)]
                before = {path: path.read_bytes() for path in other_files}
                _, conversation = request('/api/review/annotations?dataset=Conversation_')
                row = next(r for r in conversation['rows'] if r['method'] == 'HippoRag' and r['id'] == CID and r['turn'] == 1)
                payload = {'id': CID, 'turn': 1, 'changes': {'notes': 'Only this Conversation run'},
                           'expected_version': row['annotation_versions']['WN']}
                self.assertEqual(request('/api/review/HippoRag/WN?dataset=Conversation_', payload)[0], 200)
                self.assertTrue(all(path.read_bytes() == raw for path, raw in before.items()))
                self.assertEqual(request('/api/review/Vector/WN?dataset=convos_', update)[0], 409)
                for path in ['/review', '/results', '/api/review/annotations', '/api/review/turn', '/api/results']:
                    self.assertEqual(request(path + '?dataset=unknown')[0], 400)
                self.assertEqual(request('/api/review/Vector/WN?dataset=unknown', update)[0], 400)
                self.assertEqual(c_export.read_bytes(), c_before)
                broken = runs / LEGACY_RUNS['HippoRag'] / 'annotations' / 'PS.json'
                broken.write_text('{invalid json')
                status, data = request('/api/results?dataset=convos_&source=live')
                self.assertEqual(status, 200)
                self.assertFalse(data['methods']['HippoRag']['available'])
                self.assertIsNone(data['methods']['HippoRag']['profile_counts']['PS'])
                self.assertNotIn('pairs', data['methods']['HippoRag'])
                self.assertTrue(data['methods']['Vector']['available'])
                self.assertEqual(broken.read_text(), '{invalid json')
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
