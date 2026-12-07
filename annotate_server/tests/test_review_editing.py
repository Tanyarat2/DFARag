"""Direct review edits preserve exports and back up originals before replacement."""
import copy
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from annotation_server import make_handler
from make_result_review import RUNS, annotation_version, read_annotations
from result_store import ResultStore, ReviewConflict
from tests.test_agreement_results import profiles_fixture, write_exports

ROW = {'key': 'case#1', 'id': 'case', 'turn': 1, 'conversation_number': 'C01'}


def record():
    return {'id': 'case', 'turn': 1, 'annotator': 'WN', 'conversation_number': 'C01',
            'failure_types': ['E4'], 'failure_type': 'E4', 'notes': 'Original notes',
            'review_complete': False, 'flagged_for_review': True,
            'gold_assessment': 'questionable', 'gold_notes': 'Original gold check',
            'evidence': [{'source': 'RAG answer', 'locator': 'answer', 'quote': 'Evidence quote'}],
            'legacy_failure_types': ['grounding'], 'custom_field': {'keep': 7}}


def prepare(root):
    results, runs = root / 'results', root / 'runs'
    results.mkdir(); runs.mkdir()
    profiles = profiles_fixture()
    profiles['WN']['case#1'] = record()
    write_exports(results, profiles)
    for run in RUNS.values():
        work = runs / run
        work.mkdir()
        inputs, judged = [], []
        for cid, n in [('case', 3), ('other', 1)]:
            messages = []
            for i in range(n):
                messages.extend([{'role': 'user', 'content': f'{cid} question {i + 1}'},
                                 {'role': 'assistant', 'content': 'Saved answer'}])
            inputs.append({'id': cid, 'conversation': messages, 'metadata': {'collection': 'review-test'}})
            judged.append({'id': cid, 'evaluation': {'turn_evaluations': [
                {'turn': i + 1, 'label': 'incorrect', 'scores': {'conditioned_score': .3}}
                for i in range(n)]}})
        (work / 'input.json').write_text(json.dumps(inputs), encoding='utf-8')
        (work / 'out.mtrag.json').write_text(json.dumps(judged), encoding='utf-8')
    return results, runs, profiles


class ResultStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ResultStore(Path(self.temp.name))
        self.path = self.store.path('Vector', 'WN')
        self.path.parent.mkdir()
        self.other = {'id': 'other', 'turn': 1, 'annotator': 'WN', 'failure_types': ['E9']}
        self.path.write_text(json.dumps([record(), self.other]), encoding='utf-8')

    def test_update_preserves_fields_other_turns_and_original_backup(self):
        before = self.path.read_bytes()
        saved = self.store.save('Vector', 'WN', ROW,
            {'failure_types': ['E5', 'E9'], 'failure_type': '', 'notes': 'Reviewed'}, annotation_version(record()))
        rows = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(rows[1], self.other)
        for key in ('evidence', 'legacy_failure_types', 'custom_field', 'flagged_for_review', 'gold_notes'):
            self.assertEqual(rows[0][key], record()[key])
        self.assertEqual(rows[0]['failure_types'], ['E5', 'E9'])
        self.assertEqual(rows[0]['failure_type'], '')
        self.assertEqual(rows[0]['conversation_number'], 'C01')
        self.assertEqual((self.store.root / saved['backup']).read_bytes(), before)
        self.assertEqual(saved['version'], annotation_version(rows[0]))

    def test_stale_decision_cannot_overwrite_newer_file(self):
        changed = dict(record(), notes='Changed outside the review')
        self.path.write_text(json.dumps([changed, self.other]), encoding='utf-8')
        before = self.path.read_bytes()
        with self.assertRaises(ReviewConflict) as conflict:
            self.store.save('Vector', 'WN', ROW, {'notes': 'Stale edit'}, annotation_version(record()))
        self.assertEqual(conflict.exception.record, changed)
        self.assertEqual(self.path.read_bytes(), before)

    def test_other_turn_changes_are_merged_and_new_profile_can_be_created(self):
        other = dict(self.other, notes='Newer unrelated decision')
        self.path.write_text(json.dumps([record(), other]), encoding='utf-8')
        self.store.save('Vector', 'WN', ROW, {'notes': 'Changed'}, annotation_version(record()))
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))[1], other)
        saved = self.store.save('Raptor', 'KH', ROW, {'failure_types': ['E6']}, annotation_version(None))
        self.assertEqual(saved['record']['annotator'], 'KH')
        self.assertEqual(saved['record']['failure_type'], 'E6')
        self.assertIsNone(saved['backup'])

    def test_invalid_labels_ownership_and_corrupt_exports_are_not_written(self):
        before = self.path.read_bytes()
        for changes in ({'failure_types': ['E99']}, {'failure_types': ['E5', 'excluded']},
                        {'id': 'forged'}, {'human_label': 'correct', 'failure_types': ['E4']}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.save('Vector', 'WN', ROW, changes, annotation_version(record()))
            self.assertEqual(self.path.read_bytes(), before)
        self.path.write_text('{', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.store.save('Vector', 'WN', ROW, {'notes': 'Unsafe'}, annotation_version(record()))
        self.assertEqual(self.path.read_text(), '{')
        with self.assertRaises(ValueError):
            self.store.path('../outside', 'WN')

    def test_failed_write_keeps_original_and_a_backup(self):
        before = self.path.read_bytes()
        atomic = self.store._atomic
        def write(path, raw):
            if path == self.path:
                raise OSError('Synthetic disk failure')
            return atomic(path, raw)
        with mock.patch.object(self.store, '_atomic', side_effect=write):
            with self.assertRaises(OSError):
                self.store.save('Vector', 'WN', ROW, {'notes': 'Changed'}, annotation_version(record()))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(list((self.store.root / '.review_backups').rglob('*.json'))), 1)

    def test_live_snapshot_can_be_reviewed_and_edited_without_losing_fields(self):
        snapshot = {'schema': 1, 'run': RUNS['Vector'], 'annotator': 'WN',
                    'annotations': {'case#1': record(),
                                    self.other['id'] + '#' + str(self.other['turn']): self.other}}
        self.path.write_text(json.dumps(snapshot), encoding='utf-8')
        before = self.path.read_bytes()
        profiles, warnings = read_annotations(self.path.parent, RUNS['Vector'])
        self.assertFalse(warnings)
        self.assertEqual(profiles['WN']['case#1'], record())
        self.assertEqual(self.path.read_bytes(), before)
        saved = self.store.save('Vector', 'WN', ROW, {'notes': 'Edited snapshot'},
                                annotation_version(record()))
        updated = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertIsInstance(updated, list)
        self.assertEqual(updated[1], self.other)
        self.assertEqual(updated[0]['notes'], 'Edited snapshot')
        self.assertEqual(updated[0]['evidence'], record()['evidence'])
        self.assertEqual(updated[0]['custom_field'], record()['custom_field'])
        self.assertEqual((self.store.root / saved['backup']).read_bytes(), before)

    def test_invalid_snapshot_ownership_and_shapes_are_rejected_without_changes(self):
        snapshots = [
            {'schema': 1, 'run': 'wrong', 'annotator': 'WN', 'annotations': {}},
            {'schema': 1, 'run': RUNS['Vector'], 'annotator': 'KH', 'annotations': {}},
            {'schema': 1, 'run': RUNS['Vector'], 'annotator': 'WN', 'annotations': {'case#1': 'bad'}},
            {'schema': 1, 'run': RUNS['Vector'], 'annotator': 'WN', 'annotations': {'case#1': {'id': 'wrong'}}},
            ['not an annotation'],
        ]
        for snapshot in snapshots:
            with self.subTest(snapshot=snapshot):
                self.path.write_text(json.dumps(snapshot), encoding='utf-8')
                before = self.path.read_bytes()
                with self.assertRaises(ValueError):
                    read_annotations(self.path.parent, RUNS['Vector'])
                with self.assertRaises(ValueError):
                    self.store.save('Vector', 'WN', ROW, {'notes': 'Unsafe'}, annotation_version(record()))
                self.assertEqual(self.path.read_bytes(), before)


CHECKS = r"""<pre id="test-result"></pre><script>
(async()=>{
 const result=document.getElementById('test-result'),assert=(ok,message)=>{if(!ok)throw Error(message);};
 const waitFor=async(predicate,label)=>{for(let i=0;i<120;i++){if(predicate())return;await new Promise(resolve=>setTimeout(resolve,100));}throw Error('Timed out: '+label+' / '+$('edit-feedback').textContent);};
 const choose=code=>{for(const i of document.querySelectorAll('#error-options input'))i.checked=i.value===code;$('error-options').dispatchEvent(new Event('change',{bubbles:true}));};
 const submit=$('decision-form').onsubmit;let pendingSave;
 $('decision-form').onsubmit=event=>{pendingSave=submit(event);return pendingSave;};
 const save=async()=>{$('decision-form').requestSubmit();await pendingSave;};
 try{
  assert(D.review_api==='/api/review','Live review API');
  assert(document.querySelectorAll('.overview-card').length===3,'All annotators share one overview');
  assert([...document.querySelectorAll('.overview-card')].every(card=>card.getBoundingClientRect().height>0),'All live dashboard panels are visible');
  assert($('coverage').value==='any'&&$('scope').value==='first'&&filtered.every(row=>row.conversation_target),'Default queue uses shared conversation targets');
  assert(new Set(filtered.map(row=>row.method+':'+row.id)).size===filtered.length,'Each conversation appears only once');
  $('scope').value='first';$('coverage').value='any';applyFilters();
  let copied='';Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{copied=text;}}});
  const copyRow=filtered[index],originalContexts=copyRow.contexts,originalAnswer=copyRow.answer,originalGold=copyRow.gold;
  const originalAnswerability=copyRow.answerability;
  for(const [value,label] of [['ANSWERABLE','Answerable'],['PARTIAL','Partial'],['UNANSWERABLE','Unanswerable'],['CONVERSATIONAL','Conversational'],[null,'Not recorded']]){
   copyRow.answerability=value;render();
   assert(document.getElementById('question-answerability').textContent==='Answerability: '+label,'Question metadata displays recorded answerability and handles missing values');
  }
  copyRow.answerability=originalAnswerability;render();
  const markdownSource=['## Formatted answer','','**Bold** and *emphasis*.','','- First item','- Second item','','| Name | Value |','| --- | --- |','| Example | 7 |','','```python','value = 7','```','','[Source](https://example.com/reference)','[Unsafe](javascript:alert(1))','<img src="missing" onerror="window.markdownExecuted=true">','<script>window.markdownExecuted=true;<'+ '/script>'].join('\n');
  copyRow.answer=markdownSource;copyRow.gold='**Gold stays as recorded**';render();
  const ragBody=document.querySelector('.reading>.answer .markdown-body'),goldBody=document.querySelector('.gold-answer .prose');
  assert(typeof marked!=='undefined'&&typeof DOMPurify!=='undefined','Markdown libraries bundled with review');
  assert(ragBody.querySelector('h2').textContent==='Formatted answer'&&ragBody.querySelector('strong').textContent==='Bold'&&ragBody.querySelector('em').textContent==='emphasis','Markdown headings and emphasis render');
  assert(ragBody.querySelectorAll('li').length===2&&ragBody.querySelector('table td').textContent==='Example'&&ragBody.querySelector('pre code').textContent.includes('value = 7'),'Lists, tables and fenced code render');
  const sourceLink=ragBody.querySelector('a[href]');assert(sourceLink.href==='https://example.com/reference'&&sourceLink.target==='_blank'&&sourceLink.rel.includes('noopener'),'Safe links render');
  assert(!ragBody.querySelector('script,img,svg,iframe,[onerror],a[href^="javascript:"]')&&!window.markdownExecuted,'Markdown content is sanitized');
  assert(goldBody.textContent==='**Gold stays as recorded**'&&!goldBody.querySelector('strong'),'Gold text remains literal');
  copyRow.contexts=['First full selected passage.','Second full selected passage.'];
  document.getElementById('copy-turn').click();await waitFor(()=>copied&& !document.getElementById('copy-turn').disabled,'copy turn');
  assert(copied.includes('Question\n'+copyRow.question)&&copied.includes('RAG Answer\n'+copyRow.answer)&&copied.includes('Gold Answer\n'),'Copy includes all answers and question');
  assert(copied.includes('Passage 1\nFirst full selected passage.')&&copied.includes('Passage 2\nSecond full selected passage.'),'Copy includes every selected passage');
  assert(copyRow.answer===markdownSource,'Formatting preserves the recorded answer');
  copyRow.contexts=originalContexts;copyRow.answer=originalAnswer;copyRow.gold=originalGold;render();delete navigator.clipboard;
  document.querySelector('.edit-decision[data-annotator="WN"]').click();
  assert($('decision-editor').open && $('edit-flagged').checked,'Editor opens with saved fields');
  const previous=index;document.body.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));assert(index===previous,'Modal blocks turn navigation');
  const previousE6=D.overview.annotators.WN.label_counts.E6;
  choose('E6');$('edit-notes').value='Reviewed in browser';await save();
  await waitFor(()=>!$('decision-editor').open && !saving,'first save');
  let row=D.rows.find(r=>r.method==='Vector'&&r.id==='case'&&r.turn===1);
  assert(row.annotations.WN.failure_types.join(',')==='E6','Saved labels visible');
  assert(D.overview.annotators.WN.label_counts.E6===previousE6+1,'Saved label updates the annotator chart immediately');
  assert(Number(document.querySelector('.overview-card[data-person="WN"] .distribution-row[data-code="E6"]').dataset.count)===previousE6+1,'Saved label updates the visible WN dashboard immediately');
  assert(row.annotations.WN.evidence[0].quote==='Evidence quote' && row.annotations.WN.custom_field.keep===7,'Hidden fields preserved');
  const metrics=await (await fetch('/api/results?dataset=C_')).json();
  assert(metrics.methods.Vector.rows[0].decisions.WN.labels[0]==='E6','Agreement reads saved export');
  document.querySelector('.edit-decision[data-annotator="WN"]').click();
  await fetch('/test-replace',{method:'POST'});assert(editState,'Editor stays active after reopening');choose('E7');await save();
  await waitFor(()=>!$('edit-reload').hidden && !saving,'conflict response');
  assert($('decision-editor').open && $('edit-save').disabled,'Conflict keeps draft open');
  assert(document.querySelector('#error-options input[value="E7"]').checked,'Conflict preserves unsaved choices');
  $('edit-reload').click();assert(document.querySelector('#error-options input[value="E5"]').checked,'Load latest decision');
  assert($('edit-notes').value==='External revision','Latest notes loaded');choose('E8');await save();
  await waitFor(()=>!$('decision-editor').open && !saving,'resolved save');
  row=D.rows.find(r=>r.method==='Vector'&&r.id==='case'&&r.turn===1);
  assert(row.annotations.WN.failure_types[0]==='E8','Save after conflict resolution');
  let inline=document.querySelector('.inline-editor[data-annotator="WN"]');
  assert(inline && !$('decision-editor').open,'Decisions are editable without opening Edit');
  inline.querySelector('input[value="E12"]').click();
  await waitFor(()=>row.annotations.WN.failure_types.includes('E12')&&!inlinePending(),'automatic label save');
  assert(row.annotations.WN.failure_types.includes('E8'),'Inline labels support multiple selections');
  const notes=inline.querySelector('textarea');notes.value='Automatic notes';notes.dispatchEvent(new Event('input'));notes.value='Automatic notes, latest';notes.dispatchEvent(new Event('input'));
  move(1);
  await waitFor(()=>row.annotations.WN.notes==='Automatic notes, latest'&&!inlinePending(),'notes save after navigation');move(-1);
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');
  assert(inline.querySelector('textarea').value==='Automatic notes, latest','Saved notes survive navigation');
  assert(row.annotations.WN.evidence[0].quote==='Evidence quote'&&row.annotations.WN.custom_field.keep===7,'Autosave preserves citations and other fields');
  const realFetch=window.fetch;window.fetch=()=>Promise.reject(Error('Test network failure'));
  inline.querySelector('input[value="E13"]').click();
  await waitFor(()=>inline.querySelector('.inline-feedback').classList.contains('error'),'failed autosave');
  assert(inline.querySelector('input[value="E13"]').checked&&inlinePending(),'Failed save retains draft');
  window.fetch=realFetch;inline.querySelector('.inline-actions button').click();
  await waitFor(()=>row.annotations.WN.failure_types.includes('E13')&&!inlinePending(),'retry autosave');
  inline.querySelector('textarea').focus();await fetch('/test-replace',{method:'POST'});
  inline.querySelector('input[value="E14"]').click();
  await waitFor(()=>!inline.querySelectorAll('.inline-actions button')[1].hidden,'inline conflict');
  assert(inline.querySelector('input[value="E14"]').checked,'Conflict retains inline draft');
  inline.querySelectorAll('.inline-actions button')[1].click();
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');
  assert(inline.querySelector('input[value="E5"]').checked&&!inlinePending(),'Inline conflict loads latest decision');
  $('scope').value='everything';applyFilters();
  assert(filtered[index]?.turn===1,'History view retains the active turn before dismissal');
  $('search').value=filtered[index].question;applyFilters();
  const beforeAdvanceFetch=window.fetch;
  window.fetch=(url,options)=>String(url).includes('/api/review/annotations')?Promise.reject(Error('Test refresh unavailable')):beforeAdvanceFetch(url,options);
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');
  let outcome=inline.querySelector('select');outcome.value='not_a_failure';outcome.dispatchEvent(new Event('change'));
  await waitFor(()=>filtered[index]?.id==='case'&&filtered[index]?.turn===2&&!inlinePending()&&!polling,'One Not a failure decision advances the shared queue');
  assert($('search').value===''&&filtered[index].conversation_target,'A confirmed save advances even when refresh fails and the old search hides the next turn');
  window.fetch=beforeAdvanceFetch;await refreshReview();
  const dismissedRow=D.rows.find(r=>r.method==='Vector'&&r.id==='case'&&r.turn===1),dismissedDecisions=JSON.stringify(dismissedRow.annotations);
  const historyQueue=filtered.map(r=>r.method+':'+r.id).sort(),historyFilters=['method','scope','coverage','search'].map(id=>$(id).value);
  document.getElementById('previous-dismissed-turn').click();
  assert(filtered[index]?.turn===1&&$('scope').value==='first','Previous dismissed turn opens without expanding the queue to every turn');
  assert(JSON.stringify(filtered.map(r=>r.method+':'+r.id).sort())===JSON.stringify(historyQueue),'Previous dismissed turn preserves the other conversations and one entry per conversation');
  assert(JSON.stringify(['method','scope','coverage','search'].map(id=>$(id).value))===JSON.stringify(historyFilters),'Previous dismissed turn does not change the method, queue, decisions or search filters');
  assert(document.getElementById('current-review-turn')&&JSON.stringify(D.rows.find(r=>r.key===dismissedRow.key).annotations)===dismissedDecisions,'Revisiting preserves all three saved decisions');
  reviewVersion='';await refreshReview();
  assert(filtered[index]?.turn===1,'Live refresh does not pull the reviewer away from an earlier dismissed turn');
  const earlierNotes=document.querySelector('.inline-editor[data-annotator="WN"] textarea');earlierNotes.value='Revisited dismissed turn';earlierNotes.dispatchEvent(new Event('input'));earlierNotes.dispatchEvent(new Event('blur'));
  await waitFor(()=>!inlinePending()&&!polling,'save notes on earlier dismissed turn');
  assert(filtered[index]?.turn===1&&D.rows.find(r=>r.key===dismissedRow.key).annotations.WN.notes==='Revisited dismissed turn','Earlier dismissed turns remain editable without auto-advancing');
  document.getElementById('current-review-turn').click();
  assert(filtered[index]?.turn===2&&$('scope').value==='first','Current review turn returns to the shared target');
  const beforeNewDecision=D.overview.annotators.WN.total;
  assert(filtered[index].queue_annotators.includes('WN'),'Next turn is the WN target');
  assert(!D.rows.find(r=>r.method==='Vector'&&r.id==='case'&&r.turn===1).queue_annotators.length&&filtered[index].queue_annotators.length===3,'All three reviewers move to the same target');
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');outcome=inline.querySelector('select');outcome.value='excluded';outcome.dispatchEvent(new Event('change'));
  await waitFor(()=>filtered[index]?.id==='case'&&filtered[index]?.turn===3&&!inlinePending()&&!polling,'One exclusion advances everyone to the next incorrect turn');
  assert(D.overview.annotators.WN.total===beforeNewDecision,'Changing existing labels does not count another annotation');
  assert(Number(document.querySelector('[data-overview-annotator="WN"]').textContent)===D.overview.annotators.WN.total,'Saved overall count is visible');
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');outcome=inline.querySelector('select');outcome.value='not_a_failure';outcome.dispatchEvent(new Event('change'));
  await waitFor(()=>$('review-status').textContent.includes('No more incorrect turns')&&!inlinePending()&&!polling,'One dismissal on the final turn exhausts the shared queue');
  assert(filtered[index]?.turn===3&&filtered[index].conversation_exhausted,'Final dismissed turn remains available without wrapping');
  assert(document.getElementById('conversation-exhausted-notice')?.textContent.includes('No more incorrect turns'),'The exhausted conversation visibly explains why no next incorrect turn is available');
  assert(filtered[index].annotations.PS.failure_types.includes('E12')&&filtered[index].annotations.KH.failure_types.includes('E12'),'Other reviewers failure labels are preserved when one person dismisses');
  assert(D.annotators.every(name=>D.overview.annotators[name].total===beforeNewDecision+1),'Third annotator completes the shared turn for everyone');
  inline=document.querySelector('.inline-editor[data-annotator="WN"]');outcome=inline.querySelector('select');outcome.value='clear';outcome.dispatchEvent(new Event('change'));
  await waitFor(()=>!inlinePending(),'clear saved decision');
  assert(D.annotators.every(name=>D.overview.annotators[name].total===beforeNewDecision),'Clearing one decision excludes the turn for everyone');
  render();
  const emptyEditor=document.querySelector('.inline-editor[data-annotator="WN"]');
  assert(emptyEditor.querySelector('select').value==='errors'&&!emptyEditor.querySelector('.inline-labels').hidden,'Unlabelled decisions open with Error labels and visible choices');
  assert(emptyEditor.querySelectorAll('.inline-labels input').length===16&&!emptyEditor.querySelector('.inline-labels input:checked'),'The default exposes E1-E16 without selecting a label');
  assert(!isLabelled(filtered[index].annotations.WN)&&!inlinePending(),'Showing Error labels does not create or save a decision');
  const overviewSnapshot=await (await fetch('/api/review/annotations?dataset=C_')).json();
  const savedOverview=completeOverview(overviewSnapshot.overview,overviewSnapshot.rows);
  assert(D.overview.annotators.WN.total===savedOverview.annotators.WN.total,'Overview matches saved export after edits');
  assert(JSON.stringify(D.overview.annotators)===JSON.stringify(savedOverview.annotators),'All personal distributions match the saved exports after edits and conflict reloads');
  assert(document.documentElement.scrollWidth<=window.innerWidth,'No horizontal page overflow');
  result.dataset.status='pass';result.textContent='PASS';
 }catch(error){dirty=false;result.dataset.status='fail';result.textContent=error.stack;}
})();
</script>"""


class ReviewHttpTests(unittest.TestCase):
    def test_http_page_save_conflict_and_results_refresh(self):
        with tempfile.TemporaryDirectory() as folder:
            results, runs, _ = prepare(Path(folder))
            snapshot_path = results / 'Vector' / f'annotations_{RUNS["Vector"]}_WN.json'
            original = json.loads(snapshot_path.read_text(encoding='utf-8'))
            snapshot_path.write_text(json.dumps({'schema': 1, 'run': RUNS['Vector'],
                'annotator': 'WN', 'annotations': {r['id'] + '#' + str(r['turn']): r
                                                 for r in original}}), encoding='utf-8')
            handler = make_handler(runs, results)
            handler.log_message = lambda *args: None
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True);thread.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            base = f'http://127.0.0.1:{server.server_port}'
            def request(path, data=None, origin=None):
                headers = {'Content-Type': 'application/json'}
                if origin: headers['Origin'] = origin
                url = base + path + ('&' if '?' in path else '?') + 'dataset=C_'
                req = urllib.request.Request(url, headers=headers,
                    data=json.dumps(data).encode() if data is not None else None)
                try: response = opener.open(req, timeout=10)
                except urllib.error.HTTPError as error: response = error
                with response:
                    body = response.read().decode('utf-8')
                    return response.status, body if path == '/review' else json.loads(body)
            try:
                status, page = request('/review');self.assertEqual(status, 200)
                self.assertIn('"review_api": "/api/review"', page)
                _, snapshot = request('/api/review/annotations')
                row = next(r for r in snapshot['rows'] if r['method'] == 'Vector' and r['id'] == 'case' and r['turn'] == 1)
                payload = {'id': 'case', 'turn': 1, 'expected_version': row['annotation_versions']['WN'],
                           'changes': {'failure_types': ['E6'], 'notes': 'Changed'}}
                status, saved = request('/api/review/Vector/WN', payload)
                self.assertEqual(status, 200)
                self.assertTrue(saved['saved'])
                self.assertTrue((results / saved['backup']).is_file())
                self.assertEqual(saved['record']['evidence'], record()['evidence'])
                self.assertEqual(request('/api/review/Vector/WN', payload)[0], 409)
                _, metrics = request('/api/results')
                self.assertEqual(metrics['methods']['Vector']['rows'][0]['decisions']['WN']['labels'], ['E6'])
                _, refreshed = request('/api/review/annotations')
                self.assertNotEqual(snapshot['version'], refreshed['version'])
                self.assertEqual(request('/api/review/Vector/WN', payload, 'https://unrelated.example')[0], 403)
                self.assertEqual(request('/api/review/Other/WN', payload)[0], 400)
                payload['id'] = 'missing'
                self.assertEqual(request('/api/review/Vector/WN', payload)[0], 404)
                self.assertEqual(request('/api/review/turn?method=Vector&id=case&turn=1')[0], 200)
                export_path = results / 'Vector' / f'annotations_{RUNS["Vector"]}_WN.json'
                records = json.loads(export_path.read_text(encoding='utf-8'))
                records.append({'id': 'case', 'turn': 3, 'annotator': 'WN', 'failure_types': ['E5']})
                export_path.write_text(json.dumps(records), encoding='utf-8')
                _, latest = request('/api/review/annotations')
                self.assertTrue(any(r['method'] == 'Vector' and r['turn'] == 3 for r in latest['rows']))
                status, detail = request('/api/review/turn?method=Vector&id=case&turn=3')
                self.assertEqual(status, 200)
                self.assertEqual(detail['row']['answer'], 'Saved answer')
            finally:
                server.shutdown();server.server_close();thread.join(timeout=5)

    def test_browser_edit_save_and_resolve_replaced_export(self):
        browser = next((p for p in [shutil.which('chromium'),
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'] if p and Path(p).is_file()), None)
        if not browser: self.skipTest('No browser installed')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results, runs, profiles = prepare(root)
            for name in ('PS', 'KH'):
                profiles[name]['case#3'] = {'failure_types': ['E12']}
            parent = make_handler(runs, results)
            dashboard_schema = 'current'
            def older_payload(data):
                if dashboard_schema == 'missing':
                    data.pop('overview', None)
                elif dashboard_schema == 'totals_only':
                    for person in data['overview']['annotators'].values():
                        for field in ('error_turns', 'label_counts', 'outcomes'):
                            person.pop(field, None)
                return data
            class Harness(parent):
                def respond(self, status, body, content_type='text/html; charset=utf-8', compressed=None):
                    if self.path.split('?', 1)[0] == '/review' and status == 200:
                        body = body.decode('utf-8') if isinstance(body, bytes) else body
                        if dashboard_schema != 'current':
                            body = re.sub(r'(<script id="review-data" type="application/json">)(.*?)(</script>)',
                                lambda match: match[1] + json.dumps(older_payload(json.loads(match[2]))).replace('<', r'\u003c') + match[3], body, flags=re.S)
                        body = body.replace('</body>', CHECKS + '</body>');compressed = None
                    elif self.path.split('?', 1)[0] == '/api/review/annotations' and status == 200 and dashboard_schema != 'current':
                        body = json.dumps(older_payload(json.loads(body)))
                        compressed = None
                    super().respond(status, body, content_type, compressed)
                def do_POST(self):
                    if self.path == '/test-replace':
                        path = results / 'Vector' / f'annotations_{RUNS["Vector"]}_WN.json'
                        records = json.loads(path.read_text(encoding='utf-8'))
                        records[0].update(failure_types=['E5'], failure_type='E5', notes='External revision')
                        path.write_text(json.dumps(records), encoding='utf-8')
                        self.respond_json(200, {'ok': True})
                    else: super().do_POST()
                def log_message(self, *args): pass
            server = ThreadingHTTPServer(('127.0.0.1', 0), Harness)
            thread = threading.Thread(target=server.serve_forever, daemon=True);thread.start()
            try:
                for width, dashboard_schema in ((1440, 'current'), (600, 'current'),
                                                (1440, 'totals_only'), (600, 'missing')):
                    write_exports(results, copy.deepcopy(profiles))
                    result = subprocess.run([browser, '--headless', '--disable-gpu', '--no-first-run',
                        '--no-default-browser-check', '--disable-background-networking', '--disable-extensions',
                        '--disable-sync', '--user-data-dir=' + str(root / f'profile-{width}-{dashboard_schema}'),
                        f'--window-size={width},1100', '--timeout=25000', '--virtual-time-budget=16000',
                        '--dump-dom', f'http://127.0.0.1:{server.server_port}/review?dataset=C_'],
                        capture_output=True, encoding='utf-8', errors='replace', timeout=40)
                    report = result.stdout.split('<pre id="test-result"', 1)[-1].split('</pre>', 1)[0]
                    self.assertTrue('data-status="pass"' in report,
                                    f'Width {width}, schema {dashboard_schema}: {report[-1800:]} {result.stderr[-500:]}')
                self.assertGreaterEqual(len(list((results / '.review_backups').rglob('*.json'))), 4)
            finally:
                server.shutdown();server.server_close();thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
