"""Build a self-contained HTML review of adaptive B2 questions and answers."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re
from .stage_summary import STAGE_STYLE, render_stage_summary

ROOT = Path(__file__).resolve().parents[2]


def h(value):
    return escape(str(value if value is not None else ''), quote=True)


STYLE = '''
:root{--ink:#18283a;--muted:#6a7788;--line:#e3e8ed;--wash:#f3f5f7;--paper:#fff;--teal:#06776d;--violet:#6354b4;--amber:#9b6415;font-family:Inter,Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--wash);font-size:15px;line-height:1.65}
*{box-sizing:border-box}body{margin:0}button,input,select{font:inherit}button,a,input,select,summary{outline-offset:4px}button{cursor:pointer}a{color:inherit}p{margin:0 0 12px}h1,h2,h3{line-height:1.25;margin:0}.shell{max-width:1510px;margin:auto;display:grid;grid-template-columns:246px minmax(0,1fr);min-height:100vh}.sidebar{background:#162b37;color:#edf7f7;padding:34px 24px;position:sticky;top:0;height:100vh;overflow:auto}.brand{font-size:19px;font-weight:750;letter-spacing:-.5px;display:flex;align-items:center;gap:11px}.brandmark{background:#64d7bd;color:#14372f;width:36px;height:36px;display:grid;place-items:center;border-radius:11px;font-size:12px;letter-spacing:0}.sidebar .subtle{color:#a5bac4;font-size:12px}.sidebar-label{color:#a5bac4;letter-spacing:1.4px;font-size:10px;text-transform:uppercase;margin:40px 0 14px}.nav-item{display:block;text-decoration:none;border:1px solid #36505d;background:#203946;padding:15px 13px;margin:10px 0;border-radius:12px}.nav-top{display:flex;justify-content:space-between;align-items:center;font-size:13px}.nav-item small{display:block;color:#b7c9d0;font-size:11px;margin-top:7px;line-height:1.5}.nav-count{background:#36535f;padding:1px 8px;border-radius:8px;font-size:11px}.side-note{border-top:1px solid #36505d;margin-top:32px;padding-top:20px;font-size:12px;color:#b7c9d0}.main{padding:36px 42px;min-width:0}.topline{display:flex;justify-content:space-between;align-items:center;font-size:11px;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-bottom:24px}.status-dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:#108b79;margin-right:7px}.hero{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}h1{font-size:clamp(29px,3.1vw,43px);font-weight:750;letter-spacing:-1.6px}.intro{color:var(--muted);max-width:660px;margin:12px 0 0;font-size:14px}.mode-tag{border:1px solid #cbe0dc;color:var(--teal);background:#e9f5f1;padding:8px 12px;border-radius:30px;font-size:11px;white-space:nowrap}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:26px 0 18px}.metric{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:18px 20px}.metric b{font-size:29px;line-height:1.2;display:block;letter-spacing:-1px}.metric span{font-size:11px;color:var(--muted);display:block;margin-top:6px}.notice{background:#eaf2f4;border:1px solid #d5e4e7;color:#425e68;border-radius:10px;padding:11px 15px;font-size:12px;margin-bottom:22px}.toolbar{display:grid;grid-template-columns:minmax(180px,1fr) 180px 165px auto;gap:9px;margin-bottom:10px;align-items:end}.field-label{display:block;font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin:0 0 5px}input,select{border:1px solid #d8e0e6;background:white;color:var(--ink);border-radius:9px;padding:11px 12px;width:100%;height:45px;min-width:0}.btn{border:1px solid #d8e0e6;border-radius:9px;background:#fff;color:var(--ink);height:45px;padding:9px 15px;font-size:12px}.shown{font-size:11px;color:var(--muted);margin-bottom:25px}.conversation{scroll-margin-top:18px;margin:0 0 34px}.conversation-head{display:flex;align-items:center;gap:10px;margin:22px 0 12px}.conversation-head h2{font-size:18px;letter-spacing:-.4px}.tag{display:inline-flex;align-items:center;gap:5px;border-radius:6px;padding:3px 8px;font-size:10px;line-height:1.5;font-weight:650;background:#e9eef3;color:#4d6073}.tag.teal{background:#e1f2ec;color:#06776d}.tag.amber{background:#fff0d7;color:#9b6415}.tag.violet{background:#efebfa;color:#6354b4}.case{background:white;border:1px solid var(--line);border-radius:16px;overflow:hidden;box-shadow:0 5px 22px #1a2c3d04}.case-header{padding:23px 26px;border-bottom:1px solid var(--line);background:linear-gradient(115deg,#fff,#f7fafb)}.metadata{display:flex;gap:9px 18px;align-items:center;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-bottom:15px}.id{font:11px/1.6 Consolas,monospace;overflow-wrap:anywhere;color:#6a7788}.copy{border:0;background:#eaf0f3;border-radius:5px;font-size:10px;padding:3px 7px;color:#42606d;cursor:pointer}.original-label{font-size:10px;text-transform:uppercase;letter-spacing:1.4px;color:var(--muted);font-weight:700;margin-bottom:7px}.original-question{font-size:20px;font-weight:650;letter-spacing:-.25px;margin-bottom:15px}.models{display:flex;flex-wrap:wrap;gap:7px 18px;margin:13px 0 2px;color:var(--muted);font-size:10px}.models strong{color:#465468;font-weight:600;overflow-wrap:anywhere}.probe{padding:27px 26px;border-bottom:1px solid var(--line);min-width:0}.probe:last-child{border-bottom:0}.probe-top{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:13px}.probe-number{font-size:10px;letter-spacing:1.2px;text-transform:uppercase;color:var(--teal);font-weight:750}.generated-question{font-size:20px;letter-spacing:-.35px;font-weight:650;line-height:1.5;margin-bottom:16px;overflow-wrap:anywhere}.purpose{border-left:3px solid #9c8bd4;background:#f6f3fc;padding:12px 16px;border-radius:0 9px 9px 0;margin:0 0 15px}.mini-label{font-size:10px;letter-spacing:.9px;text-transform:uppercase;font-weight:700;color:var(--violet);margin-bottom:4px}.purpose p{margin:0;font-size:13px;color:#4b426a}.reason{font-size:12px;color:var(--muted);margin:10px 0 17px}.reason b{color:#526273;font-weight:650}.answer{border:1px solid #e0e8e7;background:#f7faf9;border-radius:11px;padding:15px 17px}.answer-header{display:flex;justify-content:space-between;gap:10px;align-items:center;margin-bottom:10px}.answer-label{font-size:10px;text-transform:uppercase;letter-spacing:1.1px;color:#39665d;font-weight:700}.answer p{font-size:13px;margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.answer .models{margin-top:11px}.question-model{font-size:10px;color:var(--muted);margin:9px 0 14px;overflow-wrap:anywhere}details{border:1px solid var(--line);border-radius:9px;margin:13px 0 0;background:white}summary{font-size:11px;font-weight:650;padding:11px 13px;cursor:pointer;color:#536776}details[open]>summary{border-bottom:1px solid var(--line)}.detail-content{padding:14px 16px;font-size:12px;overflow-wrap:anywhere;white-space:pre-wrap}.detail-content p{margin-bottom:9px}blockquote{border-left:2px solid #abd7cc;padding:4px 12px;margin:10px 0;color:#45675e;font-size:12px;white-space:pre-wrap}.chunk{border-top:1px solid var(--line);padding:12px 0}.chunk:first-child{border-top:0}.chunk small{color:var(--muted);display:block;margin-bottom:5px}.chunk p{font-size:12px;white-space:pre-wrap;margin:0}.footer{border-top:1px solid var(--line);padding-top:17px;font-size:11px;color:var(--muted)}.empty{border:1px dashed #bacbd2;border-radius:12px;padding:30px;text-align:center;background:#fff;color:var(--muted)}[hidden]{display:none!important}
.data-question{padding:17px 19px;background:#edf5fb;border:1px solid #d8e6f1;border-radius:11px;margin-bottom:14px}.data-question .original-label{color:#386181}.data-question .original-question{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.original-answer{padding:15px 18px;border-left:3px solid #b5c7d7;background:#f5f7fa;border-radius:0 9px 9px 0;margin-bottom:17px}.original-answer p{font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}.source-question{font-size:12px;color:#526a7d;border-bottom:1px solid var(--line);padding-bottom:13px;margin-bottom:17px;white-space:pre-wrap;overflow-wrap:anywhere}.source-question b{display:block;font-size:10px;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px}.purpose .specific-target{border-top:1px solid #e3ddf1;margin-top:11px;padding-top:11px}.purpose .mini-label{margin-bottom:5px}.purpose-note{font-size:10px;color:var(--muted);margin:-7px 0 15px}
.case{display:grid;grid-template-columns:minmax(0,.85fr) minmax(0,1.15fr);align-items:start}.case-header{min-width:0;border-bottom:0;border-right:1px solid var(--line);height:100%}.generated-panel{min-width:0}.panel-title{padding:20px 26px 14px;border-bottom:1px solid var(--line);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:var(--teal);font-weight:750;background:#f7faf9}.panel-title small{display:block;font-size:10px;letter-spacing:0;text-transform:none;font-weight:400;color:var(--muted);margin-top:4px}.answer-header{flex-wrap:wrap}
@media(max-width:1100px){.main{padding:28px 24px}.shell{grid-template-columns:205px minmax(0,1fr)}.sidebar{padding:30px 18px}.toolbar{grid-template-columns:1fr 1fr}.hero{display:block}.mode-tag{display:inline-block;margin-top:15px}.metrics{gap:8px}.metric{padding:16px 13px}}
@media(max-width:1000px){.case{display:block}.case-header{border-right:0;border-bottom:1px solid var(--line);height:auto}}
@media(max-width:760px){.shell{display:block}.sidebar{position:static;height:auto;padding:19px}.sidebar-label,.side-note{display:none}.nav{display:flex;gap:8px;overflow-x:auto;margin-top:13px}.nav-item{min-width:160px;margin:0;padding:10px}.nav-item small{display:none}.main{padding:24px 16px}.topline{font-size:9px;gap:10px}h1{letter-spacing:-1px}.metrics{grid-template-columns:repeat(2,1fr)}.toolbar{grid-template-columns:1fr 1fr}.search-field{grid-column:1/-1}.case-header,.probe{padding:20px 17px}.original-question,.generated-question{font-size:18px}.probe-top{align-items:flex-start}.conversation-head{flex-wrap:wrap}.models{gap:5px 12px}.copy{display:none}}
.original-question{font-size:18px}.original-answer p{font-size:12px}.generated-panel .probe{padding:20px 22px}.generated-panel .generated-question{font-size:15px;line-height:1.5;margin-bottom:10px;letter-spacing:-.1px}.generated-panel .purpose p,.generated-panel .answer p{font-size:12px;line-height:1.6}.generated-panel .mini-label,.generated-panel .probe-number,.generated-panel .answer-label{font-size:9px}.generated-panel .purpose{padding:10px 13px;margin-bottom:12px}.generated-panel .purpose-note{font-size:10px}.generated-panel .detail-content{font-size:11px}.generated-panel .probe-top{gap:12px;flex-wrap:wrap}.probe-effect{margin-top:13px;border:1px solid #cbdedb;background:#eef6f3;border-radius:10px;padding:13px 15px}.effect-heading{font-size:11px;font-weight:750;color:#255e55;margin-bottom:9px}.effect-row{margin-top:9px}.effect-row b{display:block;font-size:10px;color:#426d64;margin-bottom:3px}.effect-row p{font-size:12px;line-height:1.6;margin:0;color:#385c54}.effect-note{font-size:10px;color:#60796f;margin:11px 0 0;border-top:1px solid #d6e5df;padding-top:8px}
.probe-focus{font-size:11px;color:#607187;margin-bottom:12px}.probe-focus b{color:#465b71;font-weight:650}.brief-why{font-size:12px;line-height:1.6;margin-bottom:12px;color:#4b426a;background:#f6f3fc;border-left:3px solid #b6a7de;border-radius:0 8px 8px 0;padding:10px 12px}.brief-why b{margin-right:5px}.brief-result{background:#f1f7f5;border:1px solid #d9e7e1;border-radius:9px;padding:12px 14px}.brief-result p{font-size:12px;line-height:1.6;color:#385c54;margin:0}.brief-result p+p{border-top:1px solid #dce8e2;padding-top:8px;margin-top:8px}.brief-result b{font-weight:650;margin-right:5px}.generated-panel .question-model{margin:5px 0 8px}.generated-panel .generated-question{margin-bottom:9px}.detail-content .audit-label{display:block;font-size:10px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);margin:15px 0 4px}.detail-content .audit-label:first-child{margin-top:0}.full-answer{white-space:pre-wrap;font-size:12px}
.followup-answer{margin:0 0 12px;padding:12px 14px}.followup-answer .answer-label{margin-bottom:6px}.followup-answer .answer-source{font-size:10px;line-height:1.5;color:var(--muted);margin-top:8px;overflow-wrap:anywhere}.gold-answer{background:#faf7ef;border-left-color:#d8c384}.gold-answer .original-label{color:#8b6a25}
.result-controls{display:grid;grid-template-columns:145px 220px minmax(180px,1fr);gap:12px;border:1px solid var(--line);border-radius:13px;background:white;padding:16px;margin-bottom:14px}.result-nav{grid-column:1/-1;display:flex;align-items:center;gap:10px}.result-nav .btn{height:34px;padding:5px 12px}.result-nav span{font-size:12px;color:var(--muted)}button:disabled{opacity:.4;cursor:default}.nav-item.active{background:#315950;border-color:#79c7b3}.attribution-why{margin-top:15px;border-top:1px solid #ccded5;padding-top:14px}.attribution-why h3{font-size:14px;color:#255e55;margin-bottom:8px}.attribution-why p{font-size:12px;line-height:1.65;margin-bottom:9px}.attribution-why .label-explanation{margin:13px 0;background:#fff;border:1px solid #d9e6df;border-radius:9px;padding:12px}.label-explanation h4{font-size:12px;line-height:1.5;margin:0 0 7px;color:#294c43}.related-probes{font-size:11px;line-height:1.8}.related-probes a{display:inline-block;color:#27665a;background:#eaf5f0;padding:2px 7px;margin:3px 4px 0 0;border-radius:5px;text-decoration:none}.trace-note{font-size:10px!important;color:#697c73}.evidence-source{font-size:10px;color:#577366;margin:12px 0 4px}article[id]{scroll-margin-top:20px}@media(max-width:1100px){.result-controls{grid-template-columns:1fr 1fr}.result-controls .conversation-choice{grid-column:1/-1}}@media(max-width:600px){.result-controls{grid-template-columns:1fr}.result-controls .conversation-choice{grid-column:auto}}
@media print{.sidebar,.toolbar,.shown,.topline button{display:none}.shell{display:block}.main{padding:0}.metrics{margin:15px 0}.case{box-shadow:none}.probe{break-inside:avoid}details{display:block}details::details-content{content-visibility:visible}.conversation{break-before:auto}body{background:white}.notice{font-size:10px}}
'''

STYLE += STAGE_STYLE
STYLE += '.coverage-grid{border-collapse:collapse;width:100%;font-size:11px;white-space:normal}.coverage-grid th,.coverage-grid td{border:1px solid var(--line);padding:9px;vertical-align:top;min-width:130px;text-align:left}.coverage-grid blockquote{font-size:10px;margin:6px 0}'
STYLE += '''
.nav-attribution{display:block;margin-top:8px}.nav-attribution-title{display:block;font-size:9px;line-height:1.4;color:#b7d5ce;margin-bottom:4px}.nav-attribution-labels{display:flex;gap:4px;flex-wrap:wrap}.nav-attribution-code{font-size:10px;line-height:1.5;padding:1px 5px;background:#365f57;color:#e4fff3;border:1px solid #537d70;border-radius:4px}.nav-attribution-empty{font-size:10px;color:#c1d0d5;line-height:1.5}.nav-attribution-state{display:block;margin-top:4px;font-size:9px;line-height:1.4;color:#ddc99e}
'''


def nav_attribution(cases):
    """Compact saved model findings, never annotations or inferred replacements."""
    judged = [c for c in cases if c.get('final_attribution')]
    labels = sorted({code for c in judged for code in c['final_attribution'].get('supported_failures', [])},
                    key=lambda code: (int(code[1:]) if code[1:].isdigit() else 999, code))
    chips = []
    provisional = False
    for code in labels:
        descriptions = []
        for case in judged:
            final = case['final_attribution']
            if code not in final.get('supported_failures', []):
                continue
            name = final.get('label_names', {}).get(code, code)
            scope = final.get('label_scopes', {}).get(code, '')
            later = scope.startswith('saved-experiment:')
            provisional |= later
            descriptions.append(name + (' / later saved experiment, provisional' if later else ' / saved model attribution'))
        chips.append('<span class="nav-attribution-code" title="' + h('; '.join(dict.fromkeys(descriptions)))
                     + '">' + h(code) + '</span>')
    body = ('<span class="nav-attribution-labels">' + ''.join(chips) + '</span>' if chips else
            '<span class="nav-attribution-empty">' + ('No label established' if judged else 'Not assessed') + '</span>')
    states = []
    if any(c.get('diagnostics_partial') for c in cases):
        states.append('Partial review')
    unknown = sum(e.get('result') == 'unknown' for c in cases
                  for code, e in (c.get('failure_type_coverage') or {}).items()
                  if not (str(c.get('interview_protocol', '')).startswith('stage_adaptive_v') and code in {'E1', 'E2', 'E3'}))
    if unknown:
        states.append(f'{unknown} unknown')
    if provisional:
        states.append('Includes provisional findings')
    if len(judged) < len(cases) and judged:
        states.append('Some turns not assessed')
    return ('<span class="nav-attribution"><span class="nav-attribution-title">Final failure attribution</span>'
            + body + ('<span class="nav-attribution-state">' + h(' / '.join(states)) + '</span>' if states else '') + '</span>')

def render_upstream_coverage(case):
    """Show saved requirement evidence without turning coverage states into labels."""
    matrices = case.get('upstream_matrices') or {}
    if not matrices:
        return ''
    blocks = []
    for execution, matrix in matrices.items():
        body = '<p><b>' + h(execution) + '</b></p><p>Unverified coverage observations; final fields independently inspect original records.</p>'
        if matrix['status'] != 'observed':
            blocks.append(body + '<p>' + h(matrix.get('reason')) + '</p>')
            continue
        cells = {(c['requirement_id'], c['source']): c for c in matrix['cells']}
        rows = []
        for requirement in case.get('requirements', []):
            columns = ['<th scope="row">' + h(requirement['id']) + '<br>' + h(requirement['information_need']) + '</th>']
            for source in ('indexed_chunks', 'retrieved_candidates', 'selected_context'):
                cell = cells.get((requirement['id'], source))
                if cell is None:
                    columns.append('<td>Not recorded for this execution</td>')
                    continue
                text = '<b>' + h(cell['status']) + '</b><br>' + h(cell['gap'])
                for witness in cell['witnesses']:
                    text += '<p><small>' + h(witness['record_id']) + '</small><br>' + h(witness['relationship']) + ': ' + h(witness['reason']) + '</p>'
                    text += ''.join('<blockquote>' + h(q['quote']) + '</blockquote>' for q in witness.get('evidence', []))
                columns.append('<td>' + text + '</td>')
            rows.append('<tr>' + ''.join(columns) + '</tr>')
        body += '<div style="overflow-x:auto"><table class="coverage-grid"><thead><tr><th>Requirement</th><th>Index</th><th>Candidates</th><th>Selected after rerank</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
        blocks.append(body)
    pairs = case.get('upstream_pair_checks') or {}
    if pairs:
        blocks.append('<p><b>Blinded passage comparisons</b></p>' + ''.join(
            '<p>' + h(p['execution']) + ' / ' + h(p['status']) + ': ' + h(', '.join(p.get('record_ids', []))) + '</p>'
            for p in pairs.values() if p))
    return details('Requirement coverage before and after reranking', ''.join(blocks))


SCRIPT = '''
const search=document.querySelector('#search'), category=document.querySelector('#category'), outcome=document.querySelector('#outcome'), resultSelect=document.querySelector('#result-select'), methodSelect=document.querySelector('#method-select'), queueSelect=document.querySelector('#queue-select');
let eligibleResults=[];
function metaMatches(data){return (!methodSelect.value||data.method===methodSelect.value)&&(!queueSelect.value||(data.queue||'').split(' ').includes(queueSelect.value));}
function filter(){
  let visible=0, visibleGroups=0;
  eligibleResults=[];
  if(resultSelect.options){Array.from(resultSelect.options).forEach(option=>{option.disabled=!!option.value&&!metaMatches(option.dataset);});if(resultSelect.selectedOptions[0]?.disabled)resultSelect.value='';}
  const noFilters=!search.value.trim()&&!category.value&&!outcome.value;
  document.querySelectorAll('.conversation').forEach(group=>{
    let visibleCases=0, eligibleCases=0;
    group.querySelectorAll('.case').forEach(card=>{
      const selected=!resultSelect.value||card.dataset.result===resultSelect.value;
      const allowed=metaMatches(card.dataset);
      let count=0, matching=0;
      card.querySelectorAll('.probe').forEach(probe=>{
        const match=probe.dataset.search.includes(search.value.toLowerCase().trim())&&(!category.value||probe.dataset.category===category.value)&&(!outcome.value||probe.dataset.outcome===outcome.value);
        if(match)matching++;
        const ok=selected&&allowed&&match;
        probe.hidden=!ok;if(ok){count++;visible++;}
      });
      const eligible=allowed&&(matching>0||(noFilters&&card.querySelector('.probe-empty')));
      if(eligible){eligibleCases++;eligibleResults.push({key:card.dataset.result,group:group.id});}
      card.hidden=!(selected&&eligible);
      if(!card.hidden)visibleCases++;
    });
    group.hidden=visibleCases===0;if(!group.hidden)visibleGroups++;
    const link=document.querySelector('[data-nav="'+group.id+'"]');if(link){link.hidden=eligibleCases===0;if(link.classList)link.classList.toggle('active',!group.hidden);}
  });
  document.querySelector('#shown').textContent=visible+' generated questions shown';
  document.querySelector('#empty').hidden=visibleGroups!==0;
  const position=eligibleResults.findIndex(r=>r.key===resultSelect.value);
  document.querySelector('#result-position').textContent=position<0?'All · '+eligibleResults.length+' turns':(position+1)+' / '+eligibleResults.length;
  document.querySelector('#prev-result').disabled=position<=0;
  document.querySelector('#next-result').disabled=!eligibleResults.length||position===eligibleResults.length-1;
}
[search,category,outcome,resultSelect,methodSelect,queueSelect].forEach(control=>control.addEventListener('input',filter));
document.querySelector('#reset-filters').addEventListener('click',()=>{[search,category,outcome,resultSelect,methodSelect,queueSelect].forEach(control=>control.value='');filter();});
function moveResult(step){const position=eligibleResults.findIndex(r=>r.key===resultSelect.value),next=position<0?0:position+step;if(eligibleResults[next]){resultSelect.value=eligibleResults[next].key;filter();}}
document.querySelector('#prev-result').addEventListener('click',()=>moveResult(-1));
document.querySelector('#next-result').addEventListener('click',()=>moveResult(1));
document.querySelectorAll('[data-nav]').forEach(link=>link.addEventListener('click',event=>{const first=eligibleResults.find(r=>r.group===link.dataset.nav);if(first){event.preventDefault();resultSelect.value=first.key;filter();document.getElementById(first.group).scrollIntoView({behavior:'smooth'});}}));
document.querySelectorAll('[data-probe-link]').forEach(link=>link.addEventListener('click',event=>{event.preventDefault();resultSelect.value=link.closest('.case').dataset.result;[search,category,outcome].forEach(control=>control.value='');filter();document.querySelector(link.getAttribute('href')).scrollIntoView({behavior:'smooth'});}));
document.querySelector('#print').addEventListener('click',()=>window.print());
document.querySelectorAll('[data-copy]').forEach(button=>button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(button.dataset.copy);button.textContent='Copied';setTimeout(()=>button.textContent='Copy ID',1600);}catch{button.textContent='Select ID to copy';}}));
filter();
'''


def metadata_index(source_data):
    paths = list(source_data.glob('*.json')) if source_data.is_dir() else [source_data]
    index = {}
    for path in paths:
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(raw, list):
            for row in raw:
                if isinstance(row, dict) and row.get('case_id'):
                    index[row['case_id']] = {key: row.get(key) for key in ('conversation_number', 'id', 'turn', 'method', 'gold')}
    return index


def model(case, role, fallback='Not recorded'):
    return case.get('model_settings', {}).get(role, {}).get('model') or fallback


def details(title, body):
    return f'<details><summary>{h(title)}</summary><div class="detail-content">{body}</div></details>'


def purpose_guide(category):
    """Explain the saved category without inventing a model's reasoning."""
    return {
        'claim_verification_questions': (
            'Check whether the saved passages contain evidence that supports or contradicts '
            'a claim relevant to the original question and RAG answer.'),
        'missing_information_questions': (
            'Look in the saved passages for information needed to answer the original '
            'question that the RAG answer may have left out.'),
    }.get(category, 'Look in the saved passages for evidence about the specific information below.')


def probe_effect(probe, chunks, review):
    """Summarize recorded outcomes and tentative leads, without classifying a failure."""
    trace = probe.get('rag_trace') or {}
    if probe.get('evidence_scope'):
        verification = probe.get('evidence_verification') or {}
        return (
            f'Scoped answer review: {verification.get("status", "pending")}. '
            + verification.get('reason', 'Independent evidence verification is not yet recorded.'),
            probe.get('expected_information_gain', 'Inspect this observation alongside the original evidence.'),
            'Use this scoped observation in the final E1–E16 classification shown beside the original question. '
            'An answer about what the original response says does not establish that its claims are true.')
    if trace.get('abstained') is True:
        return (
            'The answering model abstained: it could not provide a supported answer from the saved selected passages.',
            'Unresolved evidence coverage. Retrieval, context selection and generation cannot be separated by this result alone.',
            'Inspect the full selected context first. Then compare it with the original retrieved documents: '
            'was relevant evidence retrieved but not selected, never retrieved, or overlooked by the answering model?')
    citations = trace.get('answer_evidence') or []
    passages = {p.get('chunk_id'): p.get('text', '') for p in chunks or []}
    quotes_match = bool(citations) and all(
        c.get('quote') and c.get('quote') in passages.get(c.get('chunk_id'), '') for c in citations)
    if trace.get('abstained') is False and quotes_match:
        observation = (f'The follow-up produced an answer with {len(citations)} citation(s) whose quoted text '
                       'matches the saved selected passages.')
        if probe.get('category') == 'missing_information_questions' and review.get('accepted'):
            return (
                observation,
                'Possible generation omission: the reviewer targeted information missing from the original answer, '
                'and this probe surfaced a cited answer from context already available.',
                'Check that the quotes actually answer the original user request and that the original RAG answer '
                'omitted that information. If confirmed, this supports a generation-side omission for this aspect.')
        return (
            observation,
            'Evidence is available for checking the original claim. This result does not yet establish whether '
            'the claim is supported or contradicted.',
            'Compare the original claim with the follow-up answer and exact quotes. A wrong or unsupported claim '
            'despite sufficient selected evidence would point toward a generation problem for that claim.')
    return (
        'No supported outcome with matching saved-passage quotes is recorded for this probe.',
        'Unresolved; no attribution lead can be justified from the recorded outcome.',
        'Review the answer and evidence before using this probe for failure attribution.')


def probe_fingerprint(probe):
    """Display notes expire if the underlying answer or review changes."""
    value = {key: probe.get(key) for key in ('question', 'response', 'category', 'evidence_scope',
                                            'question_review', 'evidence_verification', 'rag_trace')}
    for key in ('anchor', 'check_type'):
        if key in probe:
            value[key] = probe[key]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def short_text(value, words=28):
    parts = str(value or '').split()
    return ' '.join(parts[:words]) + (' …' if len(parts) > words else '')


def brief_probe(probe, review, note=None):
    """Keep the default view short; full recorded reasoning remains expandable."""
    if (note and note.get('probe_sha256') == probe_fingerprint(probe)
            and all(isinstance(note.get(k), str) and note[k].strip() for k in ('focus', 'why', 'result', 'next'))):
        return {key: note[key] for key in ('focus', 'why', 'result', 'next')}, 'Display-only summary of the recorded evidence and reviews.'
    scope = probe.get('evidence_scope')
    missing = probe.get('category') == 'missing_information_questions'
    focus = 'Original question · missing detail' if missing else 'Question / RAG answer · claim check'
    anchor = probe.get('anchor') or {}
    focus = {'question': 'Original question', 'original_rag_answer': 'RAG answer'}.get(anchor.get('source'), focus)
    target = short_text(review.get('factual_target') or 'the requested information', 18)
    why = ('Check a possibly missing detail: ' if missing else 'Check a claim about: ') + target
    why = {
        'claim_support': 'Check whether the selected passages support the quoted RAG claim.',
        'turn_alignment': 'Check whether the answer addresses this turn rather than an earlier question.',
        'requested_omission': 'Check whether the answer missed an essential detail that the user requested.',
        'evidence_interpretation': 'Check whether the answer preserves the meaning and relationships in its evidence.',
        'timeline': 'Check the answer’s dates or event order against the selected evidence.',
        'numerical': 'Check the answer’s quantity, units or calculation against the selected evidence.',
        'evidence_availability': 'Check whether the saved evidence resolves this specific question or claim.',
        'retrieval_coverage': 'Check whether retrieval found evidence needed for this question, using references as a guide.',
        'retrieval_relevance': 'Check whether the retrieved passages address the current question.',
        'selection_retention': 'Check whether useful retrieved evidence was lost during selection.',
        'selection_precision': 'Check whether selection prioritized useful evidence for this turn.',
    }.get(probe.get('check_type'), why)
    verification = probe.get('evidence_verification') or {}
    status = verification.get('status')
    reason = verification.get('reason') or ''
    if reason:
        sentences = re.split(r'(?<=[.!?])\s+', reason)
        # Show the recorded limitation when one is present, rather than hiding it
        # behind an opening sentence accepting part of the answer.
        sentence = next((s for s in sentences if re.search(
            r'\b(?:does not|do not|cannot|overstates|not establish|not supported|limitation)\b', s, re.I)), sentences[0])
        label = {'supported': 'Reviewer accepted this scoped answer. ',
                 'unsupported': 'Reviewer rejected this follow-up answer. ',
                 'uncertain': 'Unresolved. '}.get(status, '')
        result = label + short_text(sentence, 28)
    elif (probe.get('rag_trace') or {}).get('abstained') is True:
        result = 'The probe could not answer from the saved passages; support remains unresolved.'
    else:
        result = 'The probe returned an answer. Inspect its quotes before drawing an attribution conclusion.'
    if status == 'unsupported':
        next_check = 'Recheck the follow-up answer before using it as evidence.'
    elif scope in {'experiment_retrieval', 'experiment_selection'}:
        next_check = 'Use this to inspect the later experiment; original-answer causation still needs its original trace.'
    elif scope == 'retrieval_review':
        next_check = 'Compare useful retrieved evidence with what selection retained.'
    elif scope == 'selection_review':
        next_check = 'Check whether this selection loss explains a material gap in the original answer.'
    elif scope in {'reference_documents', 'reference_answer'}:
        next_check = 'Check whether this reference information was available to the original generator.'
    elif scope == 'original_answer':
        next_check = 'Check those claims against selected passages; confirming their wording does not verify their truth.'
    elif (probe.get('rag_trace') or {}).get('abstained') is True:
        next_check = 'Inspect original retrieved candidates if available; keep the cause unresolved.'
    else:
        next_check = 'Compare this finding with the original question and RAG answer.'
    finding = verification.get('finding') or {}
    if status == 'supported' and finding.get('kind') in {'retrieval', 'selection'}:
        stage = 'Retrieved' if finding['kind'] == 'retrieval' else 'Selected'
        result = stage + ' evidence: ' + finding.get('coverage', 'unknown') + '. ' + short_text(finding.get('reason'), 25)
        if finding['kind'] == 'retrieval':
            if finding.get('coverage') in {'none', 'unknown'}:
                next_check = 'Skip selection loss for this need; no useful retrieved evidence was established.'
            else:
                next_check = 'Check whether selection retained this specific supported information or equivalent evidence.'
            if scope == 'experiment_retrieval':
                next_check += ' This concerns the later experiment.'
    elif status == 'supported' and finding.get('kind') == 'alignment':
        result = ('Current request: ' + finding.get('relationship', 'unclear').replace('_', ' ') + '. '
                  + short_text(finding.get('reason'), 25))
    if probe.get('answer_validation_failure'):
        result = 'No model answer was accepted: citation/schema validation failed after repair.'
        next_check = 'This probe supplies no attribution evidence. Inspect the saved failed replies or another available check.'
    return {'focus': focus, 'why': why, 'result': result, 'next': next_check}, (
        'Focus is a guide from the recorded question category; the finding is an extract of the review, '
        'not a new failure judgment. Full text is retained below.')


def render_report(groups, metadata, source_name, notes=None):
    notes = notes or {}
    all_types = any((r.get('evidence_case') or {}).get('coverage_protocol') == 'all_types_v1'
                    for g in groups for r in g['failed_turns'])
    guided = all_types or any(g.get('answer_mode') == 'reference_assisted_record_diagnostics' for g in groups)
    report_title = 'B2 Diagnostic Review — reference-assisted record analysis' if guided else 'B2 Diagnostic Review — RAPTOR saved-context pilot'
    mode_label = 'Reference-assisted diagnostics' if guided else 'Saved-context pilot'
    if all_types:
        mode_label = 'All 16 failure-type checks'
    if any(str(r.get('interview_protocol', '')).startswith('stage_adaptive_v') for g in groups for r in g['failed_turns']):
        mode_label = 'Stage-adaptive E4-E16 checks'
    mode_note = ('Questions inspect named scopes of the frozen original records. Gold is evaluator-only; '
                 'missing original retrieval stays unknown. No live RAG execution is performed.' if guided else
                 'New answers use the original turn’s frozen passages. No fresh RAPTOR retrieval is performed.')
    if groups and all(g.get('answer_mode') in {'live_native_raptor', 'live_native_rag'} for g in groups):
        native_label = 'RAPTOR' if all(g.get('answer_mode') == 'live_native_raptor' for g in groups) else 'RAG'
        report_title = 'B2 Diagnostic Review — live native ' + native_label
        mode_label = 'Live native ' + native_label
        mode_note = ('New questions run fresh retrieval against the existing native indexes, followed by '
                     'the native reranker and Qwen answer model. Original and diagnostic history are retained. '
                     'Later probe answers do not establish the original failure cause.')
    if any((r.get('evidence_case') or {}).get('stage_audit') for g in groups for r in g['failed_turns']):
        mode_note = ('Original records and later saved experiments have separate scopes. '
                     'Later retrieval/selection observations cannot establish the original answer’s cause. '
                     'Gold is evaluator-only. No fresh retrieval is performed.')
    reading_note = ('Read Focus → Why → Finding → Next check. Short notes summarise recorded observations, '
                    'not confirmed failure causes. Answers are shown below their questions; open “Review & evidence” for the complete review and quotes.')
    if groups and all(r.get('status') == 'prepared' for g in groups for r in g['failed_turns']):
        reading_note = 'Prepared inputs only: no follow-up questions or answers have been generated yet. Run B2 to produce results. '
    if groups and all(r.get('access_policy') == 'gold_blind_interview_v1'
                      for g in groups for r in g['failed_turns']):
        mode_label += ' / Gold-blind interview'
        report_title = 'B2 Diagnostic Review / Gold-blind interview'
        mode_note += (' Questions, question review and diagnostic answers cannot access gold. '
                      'Only evaluation can use references; its verdicts are not fed back into questions.')
    no_gold = bool(groups) and all(r.get('access_policy') == 'observed_records_only_v1'
                                  for g in groups for r in g['failed_turns'])
    if no_gold:
        mode_label = 'Evidence-only E1-E16 attribution'
        report_title = 'B2 Diagnostic Review / No gold access'
        mode_note = ('No model role uses reference answers/documents, task answerability, reference-match metrics '
                     'or human decisions. Each field independently checks observed records. '
                     'Missing prerequisites remain unknown. No fresh retrieval is performed.')
    case_count = sum(len(g['failed_turns']) for g in groups)
    question_count = sum(len(r['turns']) for g in groups for r in g['failed_turns'])
    abstentions = sum(t.get('rag_trace', {}).get('abstained') is True
                      for g in groups for r in g['failed_turns'] for t in r['turns'])
    nav, sections = [], []
    result_options = ['<option value="" selected>All conversations and turns</option>']
    available_methods = set()
    for group_number, group in enumerate(groups, 1):
        cid = group['conversation_id']
        first = group['failed_turns'][0] if group['failed_turns'] else {}
        meta = metadata.get(first.get('query_id'), {})
        number = first.get('conversation_number') or meta.get('conversation_number') or f'Conversation {group_number}'
        rag = first.get('source_method') or meta.get('method') or 'Not recorded'
        anchor = f'conversation-{group_number}'
        total = sum(len(r['turns']) for r in group['failed_turns'])
        nav.append(f'<a class="nav-item" data-nav="{anchor}" href="#{anchor}"><span class="nav-top"><b>{h(number)}</b><span class="nav-count">{total} Q</span></span>{nav_attribution(group["failed_turns"])}<small>{h(rag)} · {h(first.get("question", "No recorded turn"))}</small></a>')
        cards = []
        for case in group['failed_turns']:
            info = metadata.get(case['query_id'], {})
            case_number = case.get('conversation_number') or info.get('conversation_number') or number
            turn = case.get('original_turn', info.get('turn', 'Not recorded'))
            result_key = f'result-{len(result_options)}'
            case_method = case.get('source_method') or info.get('method') or rag
            available_methods.add(case_method)
            classification_status = (case.get('final_attribution') or {}).get('attribution_status')
            queues = [{'established': 'established', 'no_failure': 'no_failure'}.get(classification_status, 'unresolved')]
            if case.get('status') == 'prepared':
                queues = ['prepared']
            if case.get('diagnostics_partial'):
                queues.append('partial_interview')
            queue_tags = ' '.join(queues)
            selected_result = ''
            result_options.append(f'<option value="{result_key}" data-method="{h(case_method)}" data-queue="{queue_tags}"{selected_result}>{h(case_number)} · Turn {h(turn)} · {h(short_text(case.get("question"), 13))}</option>')
            generator = model(case, 'question_generation', case.get('generation_model') or 'Not recorded')
            reviewer = model(case, 'question_review', case.get('reviewer_model') or 'Not recorded')
            answer_model = model(case, 'saved_context_answer')
            chunks = case.get('generation_context')
            chunk_html = ''.join(f'<div class="chunk"><small>{h(p.get("chunk_id", ""))} · {h(p.get("title", "Saved passage"))}</small><p>{h(p.get("text", ""))}</p></div>' for p in chunks or [])
            history_html = ''.join(f'<p><b>{h(m.get("role", ""))}</b><br>{h(m.get("content", ""))}</p>' for m in case.get('conversation_history', []))
            original_question = case.get('question')
            diagnostic_warning = ''
            partial_interview = (case.get('diagnostics_partial')
                                 or 'Question drafts exhausted independent review' in str(case.get('error', '')))
            if partial_interview:
                partial_reason = (f'{len(case["turns"])} accepted probe(s) retained. '
                    + ('No further draft was accepted; remaining checks are unresolved.'
                       if case.get('stop_reason') == 'question_review_exhausted'
                       or 'Question drafts exhausted independent review' in str(case.get('error', ''))
                       else 'Some diagnostic evidence remains unverified; inspect the recorded limitations.'))
                diagnostic_warning = ('<div class="notice"><b>Partial diagnostic interview</b><br>'
                    + h(partial_reason)
                    + '</div>')
            source_details = details('Conversation history & saved selected passages',
                '<div class="original-label">Prior conversation</div>' + (history_html or '<p>No previous messages.</p>')
                + '<div class="original-label">Saved selected passages</div>' + (chunk_html or '<p>None recorded.</p>'))
            if case.get('turn_intent'):
                source_details += details('Current turn action and required response',
                    h(json.dumps(case['turn_intent'], ensure_ascii=False, indent=2)))
            if case.get('investigations'):
                source_details += details('Adaptive investigation progress and stopping',
                    h(json.dumps({'interview_stop_reason': case.get('interview_stop_reason'),
                                  'stages': case['investigations']}, ensure_ascii=False, indent=2)))
            source_details += render_upstream_coverage(case)
            attribution_html = ''
            evidence_case = case.get('evidence_case')
            gold_answer = evidence_case.get('reference_answer') if evidence_case else info.get('gold')
            gold_html = ('<div class="original-answer gold-answer"><div class="original-label">Gold answer</div><p>'
                         + h(gold_answer if gold_answer is not None else 'Not recorded.') + '</p></div>')
            observed_only = case.get('access_policy') == 'observed_records_only_v1'
            if observed_only:
                gold_html = ''
            if evidence_case:
                for field, title in [('original_retrieved_candidates', 'Original retrieved candidates'),
                                     ('reference_documents', 'Gold documents · evaluator only')]:
                    if observed_only and field == 'reference_documents':
                        continue
                    records = evidence_case.get(field)
                    body = ('<p>Not recorded for the original execution.</p>' if records is None
                            else ''.join(f'<div class="chunk"><small>{h(p.get("chunk_id"))}</small><p>{h(p.get("text"))}</p></div>' for p in records)
                            or '<p>Recorded empty list.</p>')
                    source_details += details(title, body)
                source_details += details('Initial diagnostic targets & trace scope',
                    h(json.dumps({'assessment': case.get('initial_assessment'), 'trace_status': evidence_case.get('trace_status')}, ensure_ascii=False, indent=2)))
                if partial_interview:
                    source_details += details('Rejected drafts & stopping audit', h(json.dumps({
                        'stop_reason': case.get('stop_reason'), 'limitations': case.get('diagnostic_limitations'),
                        'exhaustion': case.get('draft_review_exhaustion'), 'reviews': case.get('review_decisions')},
                        ensure_ascii=False, indent=2)))
                attribution_html = render_stage_summary(case, result_key)
                routes = (case.get('routing_ledger') or {}).get('selection_routes') or []
                if routes:
                    route_html = ''.join('<p><b>' + h(r['requirement']) + '</b><br>'
                        + h('Already investigated. ' if r.get('selection_investigated') else
                            'Selection check allowed. ' if r['selection_ready'] else 'Selection check blocked. ')
                        + h(r['reason']) + '</p>' for r in routes)
                    source_details += details('Why selection checks were allowed or blocked', route_html)
            header = f'''<header class="case-header"><div class="metadata"><span class="tag teal">{h(case_method)}</span><span>Conversation <b>{h(case_number)}</b></span><span>Original turn <b>{h(turn)}</b></span><span class="id">{h(cid)}</span><button class="copy" data-copy="{h(cid)}">Copy ID</button></div><div class="data-question"><div class="original-label">Question from the data · original turn</div><div class="original-question">{h(original_question)}</div></div><div class="original-answer"><div class="original-label">RAG answer</div><p>{h(case.get('rag_answer'))}</p></div>{gold_html}{diagnostic_warning}<div class="models"><span>Question model <strong>{h(generator)}</strong></span><span>Reviewer <strong>{h(reviewer)}</strong></span></div>{source_details}{attribution_html}</header>'''
            probes = []
            for i, probe in enumerate(case['turns'], 1):
                review = probe.get('question_review') or next((r for r in case.get('review_decisions', []) if r.get('question') == probe['question'] and r.get('accepted')), {})
                purpose = review.get('factual_target') or 'Diagnostic target was not recorded.'
                reason = review.get('reason') or 'No reviewer explanation recorded.'
                trace = probe.get('rag_trace') or {}
                abstained = trace.get('abstained')
                scope = probe.get('evidence_scope')
                scope_label = {'answer_support': 'RAG answer + selected passages',
                               'type_chunking': 'question + indexed chunks + original source + gold docs',
                               'type_retrieval': 'question + retrieved passages + gold docs',
                               'type_reranking': 'question + matching retrieved/selected passages + gold docs',
                               'type_generation': 'question + RAG answer + original selected context + gold answer',
                               'retrieval_review': 'original retrieved pool + references',
                               'selection_review': 'original retrieval + selection + references',
                               'experiment_retrieval': 'later experiment retrieval + references',
                               'experiment_selection': 'later experiment retrieval + selection + references',
                               'turn_alignment': 'current question + history + RAG answer'}.get(
                                   scope, (scope or 'saved selected passages').replace('_', ' '))
                if trace.get('answer_mode') in {'live_native_raptor', 'live_native_rag'}:
                    scope_label = 'fresh native selected passages + conversation history'
                if case.get('access_policy') in {'gold_blind_interview_v1', 'observed_records_only_v1'}:
                    scope_label = scope_label.replace(' + gold docs', '').replace(' + gold answer', '').replace(' + references', '')
                if str(scope).startswith('type_') and str(probe.get('execution')).startswith('saved-experiment:'):
                    scope_label += ' · later saved experiment'
                result_label = 'Abstained · insufficient evidence' if abstained is True else f'Answered from {scope_label}' if abstained is False else 'Answer recorded'
                outcome = 'abstained' if abstained is True else 'answered'
                kind = probe.get('category', '')
                category_label = {'claim_verification_questions': 'Claim verification', 'missing_information_questions': 'Missing information'}.get(kind, kind)
                guide = purpose_guide(kind)
                if scope:
                    guide = probe.get('expected_information_gain') or guide
                answer_scope_note = f'Evidence scope: {scope_label} · frozen records, no fresh retrieval'
                citations = trace.get('answer_evidence') or []
                observation, lead, next_check = probe_effect(probe, chunks, review)
                brief, brief_source = brief_probe(probe, review, notes.get((case['query_id'], probe.get('question'))))
                evidence = ''.join(f'<div class="id">{h(c.get("chunk_id"))}</div><blockquote>{h(c.get("quote"))}</blockquote>' for c in citations)
                evidence += f'<p>Question review: {"accepted" if review.get("accepted") else "not recorded as accepted"}. This is a model assessment; exact quotes do not independently verify entailment.</p>'
                full_details = (
                    '<b class="audit-label">Specific information to look for</b><p>' + h(purpose) + '</p>'
                    + '<b class="audit-label">Recorded planning purpose</b><p>' + h(guide) + '</p>'
                    + '<b class="audit-label">Question reviewer explanation</b><p>' + h(reason) + '</p>'
                    + '<b class="audit-label">Full answer review</b><p>' + h(observation) + '</p>'
                    + '<b class="audit-label">Quotes</b>' + evidence
                    + '<b class="audit-label">About the short summary</b><p>' + h(brief_source) + '</p>')
                if trace.get('answer_mode') in {'live_native_raptor', 'live_native_rag'}:
                    full_details += ('<b class="audit-label">Live retrieval and generation traces</b><pre>'
                                     + h(json.dumps(trace, ensure_ascii=False, indent=2)) + '</pre>')
                investigated = ', '.join(probe.get('check_codes') or ([probe['check_code']] if probe.get('check_code') else []))
                if probe.get('probe_target'):
                    full_details += ('<b class="audit-label">Diagnostic target</b><p>'
                                     + h(probe['probe_target'].replace('_', ' ')) + '</p>')
                investigation_review = probe.get('investigation_review')
                if probe.get('upstream_selection'):
                    full_details += ('<b class="audit-label">Why this upstream comparison was selected</b><pre>'
                        + h(json.dumps(probe['upstream_selection'], ensure_ascii=False, indent=2)) + '</pre>')
                if probe.get('upstream_pair_check'):
                    full_details += ('<b class="audit-label">Passage comparison in both orders</b><pre>'
                        + h(json.dumps(probe['upstream_pair_check'], ensure_ascii=False, indent=2)) + '</pre>')
                if investigation_review:
                    full_details += '<b class="audit-label">Blind investigation after this answer</b>'
                    for hypothesis in investigation_review.get('hypotheses', []):
                        full_details += ('<p><b>' + h(hypothesis['code'] + ': ' + hypothesis['state'])
                                         + '</b><br>' + h(hypothesis['reason']) + '</p>')
                    next_check = investigation_review.get('next_check')
                    full_details += ('<p><b>Next comparison:</b> ' + h(next_check['goal'] if next_check else
                        investigation_review.get('stop_reason', 'No further available comparison.')) + '</p>'
                        + '<p>This blind review guides questioning; it is not a final failure label.</p>')
                if investigated:
                    full_details = ('<b class="audit-label">Failure type investigated</b><p>'
                        + h(investigated) + ' — checks, not preassigned failures.</p>' + full_details)
                if probe.get('blind_screen'):
                    full_details += ('<b class="audit-label">Blind coverage screen (before evaluation)</b><pre>'
                                     + h(json.dumps(probe['blind_screen'], ensure_ascii=False, indent=2)) + '</pre>')
                if probe.get('anchor'):
                    full_details += ('<b class="audit-label">Original text that prompted this question</b>'
                                     + '<p>' + h(probe['anchor'].get('source')) + '</p><blockquote>'
                                     + h(probe['anchor'].get('quote')) + '</blockquote>')
                if (probe.get('evidence_verification') or {}).get('finding'):
                    full_details += ('<b class="audit-label">Structured evidence finding</b><pre>'
                        + h(json.dumps(probe['evidence_verification']['finding'], ensure_ascii=False, indent=2)) + '</pre>')
                if probe.get('verification_validation_failure'):
                    full_details += ('<b class="audit-label">Verification failed validation</b><p>'
                        + h('Recorded as uncertain by the validator, not accepted as a model finding. '
                            + probe['verification_validation_failure'].get('error', '')) + '</p><p>'
                        + h('Raw replies and validation errors: '
                            + probe['verification_validation_failure'].get('audit_file', '')) + '</p>')
                if probe.get('answer_validation_failure'):
                    full_details += ('<b class="audit-label">Answer failed validation</b><p>'
                        + h('Administrative abstention, not an accepted model answer. '
                            + probe['answer_validation_failure'].get('error', '')) + '</p><p>'
                        + h('Raw replies and validation errors: '
                            + probe['answer_validation_failure'].get('audit_file', '')) + '</p>')
                search = json.dumps([rag, cid, case_number, turn, generator, reviewer, original_question,
                                     probe.get('question'), guide, purpose, reason, probe.get('response'), category_label,
                                     observation, lead, next_check, *brief.values()], ensure_ascii=False).lower()
                used_answer_model = trace.get('pipeline_metadata', {}).get('answer_model') or answer_model
                answer_origin = ('Validator abstention · no accepted model answer'
                                 if probe.get('answer_validation_failure') else
                                 f'LLM: {used_answer_model} · {result_label} · No fresh retrieval')
                if trace.get('answer_mode') in {'live_native_raptor', 'live_native_rag'}:
                    native_method = trace.get('source_method') or 'Native RAPTOR'
                    answer_origin = f'{native_method} · Fresh retrieval · LLM: {used_answer_model}'
                checked_type = (' · Investigating ' + investigated) if investigated else ''
                probes.append(f'''<article class="probe" id="{result_key}-probe-{i}" data-category="{h(kind)}" data-outcome="{outcome}" data-search="{h(search)}">
<div class="probe-top"><span class="probe-number">LLM-generated question {i:02d}</span><span class="tag violet">{h(category_label)}</span></div>
<h3 class="generated-question">{h(probe.get('question'))}</h3>
<div class="answer followup-answer"><div class="answer-label">Answer to this question</div><p>{h(probe.get('response'))}</p><div class="answer-source">{h(answer_origin)}</div></div>
<div class="question-model">Generated by <b>{h(generator)}</b> · Read: {h(scope_label)}{h(checked_type)}</div>
<div class="probe-focus"><b>Focus:</b> {h(brief['focus'])}</div>
<div class="brief-why"><b>Why:</b> {h(brief['why'])}</div>
<div class="brief-result"><p><b>Finding:</b> {h(brief['result'])}</p><p><b>Next check:</b> {h(brief['next'])}</p></div>
{details(f'Review & evidence · {len(citations)} citation(s)', full_details)}
</article>''')
            if not probes:
                empty_text = ('Questions and answers have not been generated yet.' if case.get('status') == 'prepared'
                              else 'No completed diagnostic questions recorded for this turn.')
                probes.append('<div class="probe-empty" style="padding:22px"><p>' + empty_text + '</p></div>')
            cards.append(f'<div class="case" data-result="{result_key}" data-method="{h(case_method)}" data-queue="{queue_tags}">' + header
                         + '<div class="generated-panel"><div class="panel-title">Generated follow-up questions'
                         + '<small>Questions, purpose, answers and evidence for this original turn</small></div>'
                         + ''.join(probes) + '</div></div>')
        sections.append(f'<section class="conversation" id="{anchor}"><div class="conversation-head"><h2>{h(number)}</h2><span class="tag">{h(rag)}</span><span class="tag">{total} generated question(s)</span></div>{"".join(cards)}</section>')
    metrics = ''.join(f'<div class="metric"><b>{value}</b><span>{label}</span></div>' for value, label in (
        (len(groups), 'CONVERSATIONS'), (case_count, 'ORIGINAL FAILED TURNS'),
        (question_count, 'GENERATED QUESTIONS'), (abstentions, 'ANSWER ABSTENTIONS')))
    method_names = ['Vector', 'HippoRag', 'Raptor', 'SelfRag']
    method_names += sorted(available_methods - set(method_names))
    method_options = '<option value="">All methods</option>' + ''.join(
        f'<option value="{h(name)}"' + ('' if name in available_methods else ' disabled') + '>'
        + h(name) + ('' if name in available_methods else ' · no saved results') + '</option>' for name in method_names)
    result_picker = ('<div class="result-controls">'
                     '<label><span class="field-label">Method</span><select id="method-select">' + method_options + '</select></label>'
                     '<label><span class="field-label">Queue</span><select id="queue-select">'
                     '<option value="">All result turns</option><option value="established">Attribution established</option>'
                     '<option value="unresolved">Attribution partly / unresolved</option>'
                     '<option value="no_failure">No failure attributed</option>'
                     '<option value="partial_interview">Partial interviews</option><option value="prepared">Prepared · not run</option></select></label>'
                     '<label class="conversation-choice"><span class="field-label">Choose a conversation / turn</span>'
                     '<select id="result-select">' + ''.join(result_options) + '</select></label>'
                     '<div class="result-nav"><button class="btn" id="prev-result">← Previous</button>'
                     '<span id="result-position" role="status"></span><button class="btn" id="next-result">Next →</button>'
                     '<button class="btn" id="reset-filters">Show all</button></div></div>')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{h(report_title)}</title><style>{STYLE}</style></head><body><div class="shell"><aside class="sidebar"><div class="brand"><span class="brandmark">B2</span>Diagnostic Review</div><p class="subtle" style="margin-top:10px">Dynamic follow-up questions<br>RAG failure attribution project</p><div class="sidebar-label">Conversation index</div><nav class="nav">{"".join(nav)}</nav><div class="side-note">{h(mode_label)}<br><br>{h(mode_note)}<br><br>Targets and review reasons are recorded model judgments.</div></aside><main class="main"><div class="topline"><span>Experiment / B2 adaptive Q&amp;A</span><span><i class="status-dot"></i>Local report · self-contained</span></div><div class="hero"><div><h1>Follow the questions.<br>Inspect the evidence.</h1><p class="intro">Every generated question, its diagnostic target, model, and answer — connected to the original RAG turn.</p></div><span class="mode-tag">{h(mode_label)}</span></div><div class="metrics">{metrics}</div><div class="notice"><b>How to read this:</b> {h(reading_note)}</div><div class="toolbar"><label class="search-field"><span class="field-label">Find a question or conversation</span><input id="search" type="search" placeholder="Search question, ID, model, or target…"></label><label><span class="field-label">Question type</span><select id="category"><option value="">All question types</option value="claim_verification_questions">Claim verification</option><option value="missing_information_questions">Missing information</option></select></label><label><span class="field-label">Answer outcome</span><select id="outcome"><option value="">All outcomes</option><option value="answered">Answered</option><option value="abstained">Abstained</option></select></label><button class="btn" id="print">Print / Save PDF</button></div><div class="shown" id="shown" role="status" aria-live="polite">{question_count} generated questions shown</div><div class="empty" id="empty" hidden>No questions match these filters.</div>{"".join(sections)}<footer class="footer">Source: {h(source_name)}. Conversation numbers are joined from Failure_data; model labels reflect recorded configured models. Generated locally without additional model calls.</footer></main></div><script>{SCRIPT}</script></body></html>'''


    return page.replace('<div class="toolbar">', result_picker + '<div class="toolbar">', 1)


def build_report(run_dir, source_data=None, output=None, *, refresh_index=True):
    run_dir = Path(run_dir)
    source = run_dir / 'conversations.json'
    metadata = metadata_index(Path(source_data) if source_data else ROOT / 'Failure_data')
    if source.exists():
        groups = json.loads(source.read_text(encoding='utf-8-sig'))
    else:
        # Dry-run inputs can be inspected without presenting planned work as results.
        source = run_dir / 'inputs.json'
        cases = json.loads(source.read_text(encoding='utf-8-sig')) if source.exists() else None
        if ((run_dir / 'preview_results.json').exists() or
                isinstance(cases, list) and cases and all('evidence_policy' not in c for c in cases)):
            from .preview_viewer import render_preview
            target = Path(output) if output else run_dir / 'viewer.html'
            target.write_text(render_preview(run_dir, metadata), encoding='utf-8')
            if refresh_index and target == run_dir / 'viewer.html':
                from .build_result_index import build_index
                build_index(run_dir.parent)
            return target
        settings_path = run_dir / 'model_settings.json'
        settings = json.loads(settings_path.read_text(encoding='utf-8-sig')) if settings_path.exists() else {}
        plan_path = run_dir / 'coverage_plan.json'
        coverage_plans = ({r['query_id']: r['failure_type_coverage'] for r in json.loads(plan_path.read_text(encoding='utf-8'))}
                          if plan_path.exists() else {})
        if not isinstance(cases, list) or any('conversation_id' not in c or 'evidence_policy' not in c for c in cases):
            raise ValueError('Prepared reports require evidence-guided inputs or saved conversations.json')
        manifest_path = run_dir / 'manifest.json'
        access = (json.loads(manifest_path.read_text(encoding='utf-8')).get('access_policy')
                  if manifest_path.exists() else None)
        protocol = (json.loads(manifest_path.read_text(encoding='utf-8')).get('interview_protocol')
                    if manifest_path.exists() else None)
        groups = [{'conversation_id': cid, 'answer_mode': 'reference_assisted_record_diagnostics',
                   'failed_turns': [{**c, 'evidence_case': c, 'rag_answer': c['original_rag_answer'],
                                     'status': 'prepared', 'turns': [], 'model_settings': settings,
                                     'access_policy': access, 'interview_protocol': protocol}
                                    | ({'failure_type_coverage': coverage_plans[c['query_id']]}
                                       if c['query_id'] in coverage_plans else {})
                                    for c in cases if c['conversation_id'] == cid]}
                  for cid in dict.fromkeys(c['conversation_id'] for c in cases)]
    notes_path = run_dir / 'viewer_notes.json'
    notes = {}
    if notes_path.exists():
        raw_notes = json.loads(notes_path.read_text(encoding='utf-8-sig'))
        notes = {(n['query_id'], n['question']): n for n in raw_notes.get('notes', [])}
    target = Path(output) if output else run_dir / 'viewer.html'
    target.write_text(render_report(groups, metadata, source.name, notes), encoding='utf-8')
    if refresh_index and target == run_dir / 'viewer.html':
        from .build_result_index import build_index
        build_index(run_dir.parent)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source-data', type=Path, default=ROOT / 'Failure_data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(f'Created {build_report(args.run_dir, args.source_data, args.output)}')


if __name__ == '__main__':
    main()
