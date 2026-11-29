"""Local-file navigation shared by saved reports; never fetch files or call models."""
from html import escape
import re

START = '<!-- B2_RUN_PICKER_START -->'
END = '<!-- B2_RUN_PICKER_END -->'
PICKER_SCRIPT = '''(()=>{
const header=document.getElementById('b2-run-header');
if(window.self!==window.top){header.hidden=true;return;}
document.getElementById('b2-run-select').addEventListener('change',event=>{
  if(event.target.value)window.location.assign(event.target.value);
});
})();'''


def attach_run_picker(page, reports, current):
    """Refresh one idempotent picker; sibling links work directly under file://."""
    page = re.sub(re.escape(START) + r'.*?' + re.escape(END), '', page, flags=re.S)
    options = []
    for report in reports:
        label = f'{report["name"]} — {report["state"]} · {report["questions"]} questions'
        options.append('<option value="' + escape('../' + report['path'], quote=True) + '"'
                       + (' selected' if report['name'] == current else '') + '>' + escape(label) + '</option>')
    bar = (START + '''<style>
.b2-run-header{display:flex;align-items:center;gap:20px;padding:13px 24px;background:#162b37;color:#edf7f7;border-bottom:1px solid #36505d;font:13px/1.5 Segoe UI,Arial,sans-serif}
.b2-run-header[hidden]{display:none!important}.b2-run-header b{font-size:17px;white-space:nowrap}.b2-run-header label{flex:1;max-width:900px;min-width:0}.b2-run-header label span{display:block;font-size:10px;letter-spacing:1px;text-transform:uppercase;color:#b4ccd4;margin-bottom:4px}.b2-run-header select{width:100%;height:auto;min-width:0;border:1px solid #527481;border-radius:8px;padding:9px 12px;background:#fff;color:#203b48;font:12px Segoe UI,Arial,sans-serif}.b2-run-header a{font-size:12px;white-space:nowrap;color:#bff1e0}.b2-run-header select:focus{outline:2px solid #65d6bd;outline-offset:3px}@media(max-width:650px){.b2-run-header{gap:12px;flex-wrap:wrap;padding:12px 16px}.b2-run-header label{order:3;flex-basis:100%}.b2-run-header a{margin-left:auto}}@media print{.b2-run-header{display:none}}
</style><header class="b2-run-header" id="b2-run-header"><b>B2 results</b>
<label for="b2-run-select"><span>Choose result run</span><select id="b2-run-select">'''
           + ''.join(options) + '</select></label><a href="../index.html">All results ↗</a></header>'
           + '<script>' + PICKER_SCRIPT + '</script>' + END)
    return re.sub(r'(<body\b[^>]*>)', lambda match: match.group(1) + bar, page, count=1, flags=re.I)
