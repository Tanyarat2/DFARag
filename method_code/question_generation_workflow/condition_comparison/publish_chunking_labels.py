"""Add the E1/E2/E3 step (error_classification/ESEC/single_turn/chunking_labels.py) to the published Dragon Ball
results of B0 and B1 (the B2 50-case result was removed 2026-12-12, user). Same code rule for every condition, no model call.

First run copies result/error_classification/<b>/single_turn/ to result/error_classification_other/before_chunking_labels/<b>/
and always reads from that copy, so running it again gives the same result. Writes error_classification_*, comparison_*
and metric/* in place, the original folder ESEC_dragonball/, and comparison/single_turn_chunking_labels.json (before/after, all conditions).

  .venvs/ragchecker-official/bin/python -B -m question_generation_workflow.condition_comparison.publish_chunking_labels
"""
import collections
import json
import shutil
from pathlib import Path

from error_classification.ESEC.single_turn import chunking_labels as C, run
from error_classification.evidence_staged_method.evidence.chunking_anchor import assess_chunking_anchor
from error_classification.evidence_staged_method.taxonomy.labels import CODE_TO_STAGE

RES = run.ROOT / 'result/error_classification'
OTHER = run.ROOT / 'result/error_classification_other'
RECUT = OTHER / 'chunking_e1_e2_e3/recut_64words.json'
KEYS = ('supported_failures', 'failures', 'all_supported_failures')
order = lambda labels: sorted(set(labels), key=lambda x: int(x[1:]))


def update(result, anchor, e2):
    old = {k: result.get(k) for k in (*KEYS, 'primary_failure')}
    labels, main = C.apply_labels(result['supported_failures'], result['primary_failure'], anchor, e2)
    result['chunking_labels'] = dict(policy=C.POLICY, anchor_rule_label=anchor, e2_evidence=e2 if 'E2' in labels else [],
                                     before=old, note='Applied after the engine; other audit fields describe the engine output.')
    if labels == order(old['supported_failures']) and main == old['primary_failure']:
        return result
    for key in KEYS:
        if isinstance(result.get(key), list):
            result[key] = C.apply_labels(result[key], None, anchor, e2)[0]
    result['primary_failure'] = main
    result['primary_stage'] = CODE_TO_STAGE.get(main)
    if isinstance(result.get('failures_by_stage'), dict):
        result['failures_by_stage'] = {s: [c for c in result.get('all_supported_failures') or labels if CODE_TO_STAGE[c] == s]
                                       for s in result['failures_by_stage']}
        result['selected_stages'] = [s for s, v in result['failures_by_stage'].items() if v]
    if isinstance(result.get('final_attribution'), dict):
        result['final_attribution'].update(primary_failure=main, failures=result['failures'])
    return result


def update_original_folder(preds, human, row):
    """ESEC_dragonball/ (the original B0 + RAGEC + B0-vs-B1 files): same labels as the published files. RAGEC unchanged."""
    from math import comb
    live, backup = OTHER / 'ESEC_dragonball', OTHER / 'before_chunking_labels/ESEC_dragonball'
    if not backup.exists():
        shutil.copytree(live, backup)
    read = lambda name: json.loads((backup / name).read_text())
    both, pair = read('predictions.json'), read('predictions_B0_vs_B1.json')
    for q in both:
        for item, b in ((both[q]['esec'], 'b0'), (pair[q]['B0'], 'b0'), (pair[q]['B1_xie'], 'b1')):
            old, new = preds[b][0][q], preds[b][1][q]
            assert item['primary_failure'] == old['primary_failure'] and set(item['supported_failures']) == set(old['supported_failures']), (b, q)
            item.update(primary_failure=new['primary_failure'], supported_failures=new['supported_failures'])
    score = read('score.json')
    score['esec'] = run.score({q: v['esec'] for q, v in both.items()}, human, 'supported_failures')
    b1 = run.score({q: v['B1_xie'] for q, v in pair.items()}, human, 'supported_failures')
    right = {q: [pair[q][k]['primary_failure'] == human[q] for k in ('B0', 'B1_xie')] for q in pair}
    fixes, breaks = (sum(v == w for v in right.values()) for w in ([False, True], [True, False]))
    n = fixes + breaks
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(fixes, breaks) + 1)) / 2 ** n) if n else 1.0
    run.write(live / 'predictions.json', both)
    run.write(live / 'predictions_B0_vs_B1.json', pair)
    run.write(live / 'score.json', score)
    summary = read('summary.json')
    summary['chunking_labels'] = f'{C.POLICY} applied to ESEC (B0 and B1) on 2026-12-12; engine-only files in before_chunking_labels/ESEC_dragonball/'
    run.write(live / 'summary.json', summary)
    lines = [row(m, s) for m, s in (('ESEC', score['esec']), ('B0', score['esec']), ('B0+B1 (Xie)', b1))]
    text = (backup / 'metrics.md').read_text().splitlines()
    for new in lines:
        name = new.split('|')[1]
        hits = [i for i, l in enumerate(text) if l.startswith('|' + name + '|')]
        assert len(hits) == 1, name
        text[hits[0]] = new
    text = [f'B0 → B0+B1: fixes {fixes}, breaks {breaks}, exact McNemar p = {p:.2g}.' if l.startswith('B0 → B0+B1') else l for l in text]
    (live / 'metrics.md').write_text('\n'.join(text) + '\n\nESEC rows include the E1/E2/E3 chunking step (2026-12-12). Engine-only '
                                     'files: `../before_chunking_labels/ESEC_dragonball/`.\n')
    print('ESEC_dragonball updated; fixes', fixes, 'breaks', breaks, 'p', p)


def main():
    found, rows = json.loads(RECUT.read_text())['found'], run.load_rows()
    human = {q: run.code(r['error_category']) for q, r in rows.items()}
    rule = {}
    for q, r in rows.items():
        case = run.build_case_input({k: v for k, v in r.items() if k not in run.HUMAN_FIELDS})
        rule[q] = (C.anchor_label(case, assess_chunking_anchor(case)['documents']), C.e2_evidence(case, found[q]))
    out, preds = {}, {}
    for b in ('b0', 'b1'):
        live, backup = RES / b / 'single_turn' / 'luna', OTHER / 'before_chunking_labels' / b / 'single_turn'
        if not backup.exists():
            shutil.copytree(live, backup)
        old = json.loads((backup / 'error_classification_DragonBall.json').read_text())
        new = {q: update(json.loads(json.dumps(x)), *rule[q]) for q, x in old.items()}
        preds[b] = (old, new)
        rows_out = json.loads((backup / 'comparison_DragonBall.json').read_text())
        for r in rows_out:
            x, H = new[r['case_id']], set(r['human'])
            P = set(x['supported_failures'])
            r.update(predicted=order(P), predicted_main=x['primary_failure'], main_correct=x['primary_failure'] == human[r['case_id']],
                     correct=order(H & P), missed=order(H - P), extra=order(P - H))
        score = {k: run.score(v, {q: human[q] for q in v}, 'supported_failures') for k, v in (('before', old), ('after', new))}
        metric = json.loads((backup / 'metric/DragonBall.json').read_text())
        assert metric['main_correct'] == score['before']['main_correct'] and abs(metric['macro_f1'] - score['before']['macro_f1']) < 1e-9
        metric.update(score['after'], chunking_labels=C.POLICY)
        run.write(live / 'error_classification_DragonBall.json', new)
        run.write(live / 'comparison_DragonBall.json', rows_out)
        run.write(live / 'metric/DragonBall.json', metric)
        row = lambda name, s: (f"| {name} | {s['main_correct']}/{s['cases']} | {s['accuracy']:.3f} | {s['macro_precision']:.3f} | "
                               f"{s['macro_recall']:.3f} | {s['macro_f1']:.3f} | {s['found_anywhere']}/{s['cases']} |")
        ragec = next((l for l in (backup / 'metric/DragonBall.md').read_text().splitlines() if l.startswith('| RAGEC')), None) if b == 'b0' else None
        (live / 'metric/DragonBall.md').write_text(
            f'# {b.upper()}, Dragon Ball: main label vs human label (macro over human ∪ predicted labels)\n\n'
            '| Version | Main correct | Acc | Macro-P | Macro-R | Macro-F1 | Found anywhere |\n|---|---|---|---|---|---|---|\n'
            + row('With the E1/E2/E3 step (published)', score['after']) + '\n' + row('Engine only (before)', score['before'])
            + ('\n' + ragec if ragec else '')
            + '\n\nEngine-only files: `result/error_classification_other/before_chunking_labels/`.\n')
        out[b] = score
        out[b]['listed'] = {c: sum(c in x['supported_failures'] for x in new.values()) for c in ('E1', 'E2', 'E3')}
    update_original_folder(preds, human, row)
    run.write(OTHER / 'comparison/single_turn_chunking_labels.json', out)
    show = lambda s: f"{s['main_correct']}/{s['cases']} acc {s['accuracy']:.3f} P {s['macro_precision']:.3f} R {s['macro_recall']:.3f} F1 {s['macro_f1']:.3f} found {s['found_anywhere']}"
    for b in preds:
        print(b, 'before', show(out[b]['before']), '| after', show(out[b]['after']), out[b]['listed'])


if __name__ == '__main__':
    main()
