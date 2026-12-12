"""Compact four-stage display of saved findings; never change attribution labels."""
from html import escape
import json

from .stage_evidence import experiment_findings
from .stage_viewer import render_stages
from .viewer_attribution import render_explanation, short

STAGES = [('Chunking', 1, 3), ('Retrieval', 4, 6), ('Reranking', 7, 8), ('Generation', 9, 16)]
STAGE_STYLE = '''
.stage-summary{margin:15px 0;border:1px solid #d4e1dc;border-radius:11px;background:#f7faf8;padding:14px 15px}.stage-summary h3{font-size:13px;color:#255e55;margin:0 0 9px}.stage-meta{font-size:10px;line-height:1.7;color:#60736a;margin-bottom:10px}.stage-meta b{color:#345a4d}.stage-row{display:grid;grid-template-columns:96px minmax(0,1fr);gap:11px;border-top:1px solid #dfe8e3;padding:10px 0}.stage-row:last-of-type{padding-bottom:2px}.stage-name{font-size:11px;font-weight:700;color:#354c43}.stage-name small{display:block;font-size:10px;font-weight:400;color:#748279;margin-top:2px}.stage-result{font-size:11px;font-weight:650;color:#536b60}.stage-result.supported{color:#14654b}.stage-label{display:inline-block;background:#e0efe7;color:#24583f;border-radius:5px;font-size:10px;font-weight:650;padding:2px 6px;margin:0 4px 4px 0}.stage-reason,.stage-experiment{font-size:11px!important;line-height:1.55!important;margin:3px 0 0!important;color:#53675d}.stage-experiment{font-size:10px!important;color:#7c6438}.stage-provenance{font-size:10px;color:#718077;line-height:1.5;margin:11px 0 0}.stage-summary>details{background:white;margin-top:11px}.stage-summary pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:520px){.stage-row{grid-template-columns:84px minmax(0,1fr);gap:7px}}
'''


def stage_rows(case):
    coverage = case.get('failure_type_coverage')
    if coverage:
        result = []
        for name, low, high in STAGES:
            entries = [coverage[f'E{i}'] for i in range(low, high + 1)]
            positive = [e for e in entries if e['result'] == 'supported']
            pending = any(e['result'] == 'pending' for e in entries)
            all_unknown = all(e['result'] == 'unknown' for e in entries)
            reason = (positive[0]['reason'] if positive else
                      'Type checks have not run yet.' if pending else
                      entries[0]['reason'] if all_unknown else
                      f'{sum(e["result"] in {"not_supported", "not_applicable"} for e in entries)} negative/not-applicable checks; '
                      f'{sum(e["result"] == "unknown" for e in entries)} unknown.')
            later = any(e['execution'].startswith('saved-experiment:') for e in entries)
            result.append({'stage': name, 'range': f'E{low}–E{high}', 'labels': [e['code'] for e in positive],
                           'status': 'Supported' if positive else 'Not run' if pending else
                                     'Insufficient evidence' if all_unknown else 'None established',
                           'reason': short(reason, 25),
                           'experiment_note': 'Checked against the saved upstream experiment; provisional, not original-run causation.' if later else ''})
        return result
    final = case.get('final_attribution') or {}
    evidence = case.get('evidence_case') or {}
    original = (evidence.get('stage_audit') or {}).get('original') or {}
    supported = set(final.get('supported_failures') or [])
    experiment = evidence.get('saved_experiment') or {}
    findings = case.get('saved_experiment_findings') or (experiment_findings(evidence, case.get('turns', []))
                                                       if experiment.get('available') else {})
    metrics = findings.get('metrics') or {}
    reference_count = len(metrics.get('reference_ids') or [])
    rows = []
    for name, low, high in STAGES:
        labels = [f'E{i}' for i in range(low, high + 1) if f'E{i}' in supported]
        reason = ''
        missing = False
        if name == 'Chunking':
            missing = evidence.get('indexed_chunks') is None
            reason = 'Original indexed chunks are missing.' if missing else 'No chunking label established.'
        elif name == 'Retrieval':
            missing = evidence.get('original_retrieved_candidates') is None
            reason = 'Original candidate pool is missing.' if missing else 'No retrieval label established.'
        elif name == 'Reranking':
            missing = original.get('selection') != 'available'
            reason = 'Original before/after reranking trace is missing.' if missing else 'No reranking label established.'
        else:
            missing = evidence.get('generation_context', case.get('generation_context')) is None
            reason = (final.get('answer_defect') or {}).get('summary') or (
                'Original selected context is missing.' if missing else 'No generation label established.')
        if labels and name != 'Generation':
            points = (final.get('key_points') or {}).get(labels[0]) or (
                (final.get('label_assessments') or {}).get(labels[0], {}).get('key_points') or [])
            reason = points[0] if points else 'Supported in the saved classifier result; inspect the evidence below.'
        if not final and not missing and not labels:
            reason = 'Attribution has not run for this stage.'
        note = ''
        if experiment.get('available') and name == 'Retrieval':
            note = (f'Later experiment: {len(metrics.get("retrieved_reference_ids") or [])}/{reference_count} reference passages retrieved.'
                    if reference_count else 'Later experiment: no reference passages supplied; recall is undefined.')
        elif experiment.get('available') and name == 'Reranking':
            if reference_count:
                note = (f'Later experiment: {len(metrics.get("selected_reference_ids") or [])} reference passage(s) retained; '
                        f'{len(metrics.get("dropped_reference_ids") or [])} dropped.')
                signals = ', '.join(findings.get('threshold_indications') or [])
                if signals:
                    note += f' {signals}: provisional passage-count signals only.'
            else:
                note = 'Later experiment: reference-based selection counts are undefined.'
        rows.append({'stage': name, 'range': f'E{low}–E{high}', 'labels': labels,
                     'status': 'Supported' if labels else 'Insufficient evidence' if missing else 'None established' if final else 'Not run',
                     'reason': short(reason, 25), 'experiment_note': note})
    return rows


def render_stage_summary(case, result_key):
    h = lambda value: escape(str(value if value is not None else ''), quote=True)
    final = case.get('final_attribution') or {}
    names = final.get('label_names') or {}
    primary = final.get('primary_failure') or ('Unresolved' if final else 'Not assessed')
    body = ('<section class="stage-summary"><h3>Final failure attribution</h3>'
            '<div class="stage-meta"><b>Run:</b> ' + h(case.get('status'))
            + ' · <b>Classifier:</b> ' + h(final.get('attribution_status', 'Not run').replace('_', ' '))
            + '<br><b>Primary failure:</b> ' + h(primary) + '</div>')
    if case.get('access_policy') == 'observed_records_only_v1':
        body = ('<section class="stage-summary"><h3>Independent E1-E16 field attribution</h3>'
                + '<div class="stage-meta"><b>Run:</b> ' + h(case.get('status'))
                + ' | <b>Evidence:</b> observed records only; no gold access.</div>')
    for row in stage_rows(case):
        status = ('<span class="stage-label" title="' + h(names.get(code, '')) + '">' + h(code)
                  + (' · ' + h(names[code]) if names.get(code) else '') + '</span>' for code in row['labels'])
        body += ('<div class="stage-row" data-stage="' + h(row['stage']) + '"><div class="stage-name">'
                 + h(row['stage']) + '<small>' + h(row['range']) + '</small></div><div>'
                 + (''.join(status) if row['labels'] else '<div class="stage-result">' + h(row['status']) + '</div>')
                 + '<p class="stage-reason">' + h(row['reason']) + '</p>'
                 + ('<p class="stage-experiment">' + h(row['experiment_note']) + '</p>' if row['experiment_note'] else '')
                 + '</div></div>')
    coverage = case.get('failure_type_coverage')
    if coverage:
        title = ('E4-E16 coverage (E1-E3 outside this run)' if str(case.get('interview_protocol', '')).startswith('stage_adaptive_v')
                 else 'Coverage of all 16 failure types')
        body += '<details><summary>' + title + '</summary><div class="detail-content">'
        for code, entry in coverage.items():
            link = ''
            for probe_id in entry.get('probe_ids') or ([entry['probe_id']] if entry.get('probe_id') else []):
                number = probe_id.split('_')[-1]
                link += f' <a data-probe-link href="#{h(result_key)}-probe-{h(number)}">Q{h(number)}</a>'
            origin = 'Saved experiment (provisional)' if entry['execution'].startswith('saved-experiment:') else 'Original records'
            body += ('<p><b>' + h(code + ' · ' + entry['name']) + '</b> — ' + h(entry['result'].replace('_', ' '))
                     + link + '<br>' + h(origin) + ': ' + h(short(entry['reason'], 28)) + '</p>')
            if case.get('access_policy') == 'observed_records_only_v1':
                body += '<details><summary>' + h(code) + ' conditions, observations and evidence</summary><div class="detail-content">'
                for check in entry.get('checks', []):
                    body += '<p><b>' + h(check['condition'].replace('_', ' ') + ': ' + check['status']) + '</b><br>' + h(check['reason']) + '</p>'
                for observation in entry.get('observations', []):
                    body += '<p><b>' + h('Observed: ' + observation['relationship']) + '</b><br>' + h(observation['description']) + '</p>'
                for quote in entry.get('evidence', []):
                    body += '<small>' + h(quote['chunk_id']) + '</small><blockquote>' + h(quote['quote']) + '</blockquote>'
                body += '</div></details>'
        body += '</div></details>'
    if case.get('stage_progress'):
        body += '<details><summary>Why did questioning stop in each stage?</summary><div class="detail-content">'
        for stage, progress in case['stage_progress'].items():
            body += '<p><b>' + h(stage) + '</b>: ' + h(progress.get('stop_reason', 'Not finished')) + '</p>'
            for check in progress.get('checks', []):
                body += '<p>' + h(check['code'] + ': ' + check['status'] + ' — ' + check['reason']) + '</p>'
        body += '<p>Blind information-sufficiency decisions are separate from final gold-aware failure judgments.</p></div></details>'
    note = ('Each label is scoped to its checked records. Later-experiment findings are provisional; '
            'no original causal primary is inferred.' if coverage else
            'Labels describe the original run. Later-experiment notes are provisional and do not establish its cause.')
    body += ('<p class="stage-provenance">' + h(note) + '</p><details><summary>Full reasoning, evidence &amp; provenance</summary>'
             '<div class="detail-content">' + render_explanation(case, result_key) + render_stages(case)
             + '<details><summary>Saved classifier evidence &amp; uncertainty</summary><pre>'
             + h(json.dumps({'label_evidence': final.get('label_evidence'), 'missing_evidence': final.get('missing_evidence'),
                              'limitations': final.get('limitations'), 'error': case.get('error')}, ensure_ascii=False, indent=2))
             + '</pre></details></div></details></section>')
    return body
