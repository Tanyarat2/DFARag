"""Offline paired metrics and self-contained B1/B2 review pages."""
from html import escape
import json
from pathlib import Path
from common import ACTIVE_CODES, ARMS, digest, labels, read, score, write


def tag(codes):
    return ' '.join('<span class="tag">'+escape(code)+'</span>' for code in sorted(codes, key=lambda c: int(c[1:]))) or '—'


def render(exp, progress=None):
    from Question_generation.B2.annotation_gold import gold_vote_summary
    selection = read(exp / 'selection.json')['selection']
    rows, completion_counts, cards = [], {arm: 0 for arm in ARMS}, []
    names = read(exp / 'semantic_taxonomy.json')
    version = read(exp / 'experiment_manifest.json')['version']
    for i, meta in enumerate(selection, 1):
        gold = gold_vote_summary(exp / 'frozen_gold/Annotate_result', meta)
        row = {'case': i, **meta, 'gold': sorted(gold['labels']), 'alignment_verified': i != 15}
        columns = []
        for arm in ARMS:
            folder = exp / 'arms' / arm / 'cases' / f'case_{i:03d}'
            result_path = folder / 'classification_result.json'
            result = read(result_path) if result_path.exists() else None
            row[arm] = sorted(labels(result['prediction'])) if result else None
            completion_counts[arm] += bool(result)
            diagnostic_path = folder / 'diagnostic_results.json'
            diagnostic = read(diagnostic_path)[0] if diagnostic_path.exists() else {}
            probes = ''.join('<details><summary>'+escape(t['question'])+'</summary><p>'+escape(t['response'])+'</p>'
                + '<h4>Scope checks and fresh-answer verification</h4><pre>'+escape(json.dumps({
                    'target_requirement_id': t.get('target_requirement_id'), 'scope_checks': t.get('scope_checks'),
                    'fresh_answer_check': t.get('fresh_answer_check')}, ensure_ascii=False, indent=2))+'</pre></details>'
                for t in diagnostic.get('turns', []))
            checks = ''.join('<details><summary>'+escape(c['code']+' · '+names[c['code']]['name']+' · '+c['status'])
                +'</summary><p>'+escape(c['reason'])+'</p><pre>'+escape(json.dumps(c, ensure_ascii=False, indent=2))+'</pre></details>'
                for c in result['prediction'].get('checks', [])) if result else '<p>Failure classification pending.</p>'
            columns.append('<div class="arm"><h3>'+arm.upper()+' '+tag(row[arm] or [])+'</h3><p>Interview: '
                +escape(diagnostic.get('status', 'waiting'))+' · '+str(len(diagnostic.get('turns', [])))+' answered probes</p>'
                +'<p>Stop: '+escape(diagnostic.get('termination_reason', 'not finished'))
                +(' · coverage remains unresolved' if diagnostic.get('coverage_complete') is False else '')+'</p>'
                + checks+'<h4>Generated diagnostic questions</h4>'+probes+'</div>')
        rows.append(row)
        original = read(exp / 'classifier_bases' / f'case_{i:03d}.json')
        cards.append('<section id="case-'+str(i)+'"><h2>'+escape(meta['source_method']+' · '+meta['conversation_number']+' · T'+str(meta['original_turn']))
            +'</h2><p>Gold '+tag(row['gold'])+(' · answer-variant alignment unverified' if i == 15 else '')+'</p>'
            +'<details><summary>Original exchange</summary><h4>'+escape(original['original_question'])+'</h4><p>'
            +escape(original['original_rag_answer'])+'</p></details><div class="columns">'+''.join(columns)+'</div></section>')
    paired = [r for r in rows if r['b1'] is not None and r['b2'] is not None]
    aligned = [r for r in paired if r['alignment_verified']]
    metrics = {'version': version, 'status': 'complete' if len(paired) == 16 else 'partial',
        'total_cases': 16, 'completed_by_condition': completion_counts, 'paired_cases': len(paired),
        'aligned_paired_cases': len(aligned), 'active_codes': list(ACTIVE_CODES),
        'aligned_paired_scores': {arm: score(aligned, arm) for arm in ARMS},
        'all_paired_scores': {arm: score(paired, arm) for arm in ARMS},
        'per_label_aligned': {code: {arm: {
            'tp': sum(code in r['gold'] and code in r[arm] for r in aligned),
            'fp': sum(code not in r['gold'] and code in r[arm] for r in aligned),
            'fn': sum(code in r['gold'] and code not in r[arm] for r in aligned)} for arm in ARMS} for code in ACTIVE_CODES},
        'cases': rows, 'interpretation': 'Same semantic classifier/evidence/budget ceilings; only static vs adaptive question selection differs. Partial scores use identical completed pairs.'}
    report = exp / 'report'
    report.mkdir(exist_ok=True)
    write(report / 'gold_metrics.json', metrics)
    if progress is not None:
        write(report / 'experiment_progress.json', progress)
    completion = read(exp / 'completion.json')
    write(report / 'completion.json', completion)
    summary_rows = ''.join('<tr><td>'+arm.upper()+'</td><td>'+str(completion_counts[arm])+'/16</td>'
        +''.join('<td>'+f'{metrics["aligned_paired_scores"][arm][key]:.1%}'+'</td>' for key in ('precision', 'recall', 'f1'))+'</tr>' for arm in ARMS)
    nav = ' '.join('<a href="#case-'+str(i)+'">'+str(i)+'</a>' for i in range(1,17))
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    page += '<title>Native16 V3 · B1/B2 diagnostics</title><style>body{font:15px/1.6 system-ui;background:#f4f7f8;color:#18333a;max-width:1500px;margin:auto;padding:24px}h1,h2,h3{line-height:1.3}section{background:white;border:1px solid #cddcde;border-radius:12px;padding:22px;margin:24px 0}.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px}.arm{min-width:0}.tag{display:inline-block;background:#e4efec;border-radius:4px;padding:2px 6px;font-size:12px}summary{cursor:pointer;font-weight:600}details{border:1px solid #dbe4e5;padding:10px;margin:10px 0}p,pre{white-space:pre-wrap;overflow-wrap:anywhere}pre{font:12px/1.5 monospace;max-height:500px;overflow:auto}table{border-collapse:collapse}th,td{padding:8px 18px;text-align:left;border-bottom:1px solid #cddcde}nav a{display:inline-block;padding:6px 12px}.notice{padding:12px;background:#e5edef}@media(max-width:850px){.columns{grid-template-columns:1fr}}</style>'
    page += '<h1>'+escape(version)+' · Static B1 / Adaptive B2</h1><p>Status: <b>'+escape(completion['status'])+'</b> · 6 workers · exclusive GPU stages · <a href="">Reload saved results</a></p>'
    page += '<div class="notice">B1 precommits questions before answers. B2 adapts to prior verified observations. Both use the same intent, native backend, verifier, semantic classifier and budget ceilings. E1/E3/E11 excluded. No document-count E8 label assignment. Historical B0 remains preserved.</div>'
    page += '<p>Scores use '+str(len(aligned))+'/15 aligned completed pairs. Unresolved Gold-positive labels count as missed. Missing original index evidence can leave E4 unknown. Case 15 is provisional.</p>'
    page += '<table><tr><th>Condition</th><th>Classified</th><th>Precision</th><th>Recall</th><th>F1</th></tr>'+summary_rows+'</table><nav>'+nav+'</nav>'+''.join(cards)+'</html>'
    temporary = report / 'index.html.tmp'
    temporary.write_text(page, encoding='utf-8')
    temporary.replace(report / 'index.html')
    return metrics
