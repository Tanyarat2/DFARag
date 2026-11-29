"""Build a local HTML selector for available B2 reports; no server or API needed."""
import argparse
from html import escape
import json
from pathlib import Path
from string import Template
from urllib.parse import quote
from .preview_viewer import row_identity
from .run_picker import attach_run_picker


def available_reports(root):
    reports = []
    for folder in Path(root).iterdir():
        if not folder.is_dir() or not (folder / 'viewer.html').exists():
            continue
        source = folder / 'conversations.json'
        prepared = not source.exists()
        preview = prepared and (folder / 'preview_results.json').exists()
        if prepared:
            source = folder / ('preview_results.json' if preview else 'inputs.json')
        if not source.exists():
            continue
        try:
            raw = json.loads(source.read_text(encoding='utf-8-sig'))
            if not isinstance(raw, list) or any(not isinstance(r, dict) for r in raw):
                continue
            if prepared:
                cases = raw
                conversations = len({row_identity(c)[1] for c in cases})
                questions = sum(len(v) for c in cases for v in (c.get('questions') or {}).values()) if preview else 0
                state = 'Question preview · no answers' if preview else 'Prepared · not run yet'
            else:
                cases = [c for g in raw for c in g['failed_turns']]
                conversations = len(raw)
                questions = sum(len(c['turns']) for c in cases)
                state = ('Completed' if cases and all(c.get('status') == 'complete' for c in cases)
                         else 'Partial / needs review')
                if state == 'Completed' and any(c.get('diagnostics_partial') for c in cases):
                    state = 'Completed · partial diagnostics'
        except (OSError, ValueError, TypeError, KeyError):
            continue
        reports.append({'name': folder.name, 'path': quote(folder.name, safe='') + '/viewer.html',
                        'conversations': conversations, 'turns': len(cases), 'questions': questions,
                        'methods': sorted({str(row_identity(c)[0]) for c in cases}),
                        'kind': 'preview' if preview else 'prepared' if prepared else 'diagnostic',
                        'state': state, 'modified': source.stat().st_mtime})
    return sorted(reports, key=lambda r: r['modified'], reverse=True)


def build_index(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    reports = available_reports(root)
    default = next((r['name'] for r in reports if r['questions'] and r['kind'] == 'diagnostic'),
                   next((r['name'] for r in reports if r['questions']), reports[0]['name'] if reports else None))
    options = []
    for r in reports:
        label = f'{r["name"]} — {r["state"]} · {r["questions"]} questions'
        info = f'{r["state"]} · {r["conversations"]} conversations · {r["turns"]} original turns · {r["questions"]} generated questions'
        options.append(f'<option value="{escape(r["path"], quote=True)}" data-info="{escape(info, quote=True)}" data-methods="{escape("|".join(r["methods"]), quote=True)}"'
                       + (' selected' if r['name'] == default else '') + '>' + escape(label) + '</option>')
    first = next((r for r in reports if r['name'] == default), None)
    url = first['path'] if first else 'about:blank'
    available_methods = {m for r in reports for m in r['methods']}
    names = ['Vector', 'HippoRag', 'Raptor', 'SelfRag']
    names += sorted(available_methods - set(names))
    method_options = '<option value="">All methods</option>' + ''.join(
        '<option value="' + escape(m, quote=True) + '"' + ('' if m in available_methods else ' disabled')
        + '>' + escape(m) + ('' if m in available_methods else ' · no saved results') + '</option>' for m in names)
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>B2 results</title>
<style>*{box-sizing:border-box}body{margin:0;height:100vh;height:100dvh;display:flex;flex-direction:column;font:14px/1.5 Segoe UI,Arial,sans-serif;background:#f3f5f7;color:#18303e}header{padding:16px 24px;background:#162b37;color:#eef7f6;display:flex;align-items:center;gap:24px;flex-wrap:wrap}h1{font-size:19px;margin:0;letter-spacing:-.4px}h1 span{color:#65d6bd;margin-right:7px}label{flex:1;min-width:240px;max-width:800px}label span{font-size:10px;letter-spacing:1px;text-transform:uppercase;display:block;color:#b4ccd4;margin-bottom:4px}select{width:100%;padding:10px;border:1px solid #527481;border-radius:8px;background:#fff;color:#203b48;font:12px Segoe UI,Arial,sans-serif}a{color:#c1f4e5;font-size:12px;white-space:nowrap}#info{padding:8px 24px;background:#e9f3f0;color:#3d685c;font-size:12px;border-bottom:1px solid #d7e4e0}iframe{border:0;flex:1;width:100%;min-height:0;background:#f3f5f7}.note{font-size:10px;color:#b4ccd4}select:focus,a:focus{outline:2px solid #65d6bd;outline-offset:3px}@media(max-width:650px){header{gap:12px;padding:13px 16px}h1{width:100%}label{min-width:180px}#info{padding:8px 16px}}</style></head><body>
<header><div><h1><span>B2</span>Results</h1><div class="note">Choose a run, then a conversation / turn</div></div>
<label style="max-width:175px;min-width:145px"><span>Method</span><select id="method-select">$METHOD_OPTIONS</select></label>
<label><span>Choose result run</span><select id="run-select">$OPTIONS</select></label>
<a id="open-report" href="$REPORT_URL" target="_blank" rel="noopener">Open report ↗</a></header>
<div id="info" role="status" aria-live="polite">Choose a result run above.</div>
<iframe id="report" title="Selected B2 result report" src="$REPORT_URL"></iframe>
<script>const select=document.querySelector('#run-select'), method=document.querySelector('#method-select'), frame=document.querySelector('#report'), link=document.querySelector('#open-report'), info=document.querySelector('#info');function show(){const option=select.selectedOptions[0];if(!option||option.disabled){info.textContent='No saved reports for this method.';frame.src='about:blank';link.hidden=true;return}link.hidden=false;frame.src=option.value;link.href=option.value;info.textContent=option.dataset.info}function filterRuns(){const options=Array.from(select.options);options.forEach(option=>{option.hidden=option.disabled=!!method.value&&!option.dataset.methods.split('|').includes(method.value)});if(!select.selectedOptions[0]||select.selectedOptions[0].disabled){const first=options.find(option=>!option.disabled);select.value=first?first.value:''}show()}select.addEventListener('change',show);method.addEventListener('change',filterRuns);filterRuns();</script>
</body></html>'''
    html = Template(html).substitute(OPTIONS=''.join(options), METHOD_OPTIONS=method_options, REPORT_URL=escape(url, quote=True))
    target = root / 'index.html'
    target.write_text(html, encoding='utf-8')
    # Refresh navigation in every existing report when a run is added or rebuilt.
    for report in reports:
        viewer = root / report['name'] / 'viewer.html'
        page = viewer.read_text(encoding='utf-8-sig')
        viewer.write_text(attach_run_picker(page, reports, report['name']), encoding='utf-8')
    return target


def build_all_reports(root):
    """Include legacy preview/prepared folders as well as completed interviews."""
    from .build_viewer import build_report
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and any((folder / name).exists() for name in
                                  ('conversations.json', 'preview_results.json', 'inputs.json')):
            build_report(folder, refresh_index=False)
    return build_index(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('result/question_generation'))
    parser.add_argument('--refresh-reports', action='store_true', help='Rebuild all reports, including previews, then refresh the selector')
    args = parser.parse_args()
    print(f'Created {(build_all_reports if args.refresh_reports else build_index)(args.results_dir)}')


if __name__ == '__main__':
    main()
