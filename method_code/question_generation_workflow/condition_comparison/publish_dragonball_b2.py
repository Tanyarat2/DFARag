"""Publish Dragon Ball B0+B2 (B2-H v2, gpt-5.6-luna, all 235) like B0/B1: full classifier result per case, the same
E1/E2/E3 chunking step (publish_chunking_labels.update), comparison rows and metric. Free, no model call.
Cases whose B2 packet had no question = B0 (engine-only B0 result, reused_b0). Output:
result/error_classification_new/b2/single_turn/luna/.

  .venvs/ragchecker-official/bin/python -B -m question_generation_workflow.condition_comparison.publish_dragonball_b2
"""
import json
from pathlib import Path

from question_generation_workflow.condition_comparison.publish_chunking_labels import update, order, RECUT, C, run
from error_classification.evidence_staged_method.evidence.chunking_anchor import assess_chunking_anchor

ROOT = run.ROOT
RUNS = ROOT / 'result/error_classification_other/condition_comparison/dragonball235_b2h_r1'
B0_ENGINE = ROOT / 'result/error_classification_other/before_chunking_labels/b0/single_turn/error_classification_DragonBall.json'
OUT = ROOT / 'result/error_classification_new/b2/single_turn/luna'
QMODEL = 'openai/gpt-5.6-luna (B2-H v2 questions, run question_generation_workflow/b2_hypothesis_probe/runs/dragonball235_b2h_v2_r1{,_part2})'


def main():
    rows = run.load_rows()
    human = {q: run.code(r['error_category']) for q, r in rows.items()}
    found = json.loads(RECUT.read_text())['found']
    b0 = json.loads(B0_ENGINE.read_text())
    merged = json.loads((RUNS / 'predictions_B2.json').read_text())
    engine, sources = {}, {}
    for part in sorted(d for d in RUNS.iterdir() if d.is_dir()):   # reused_b0 / questions per case from the part summaries
        for q, row in json.loads((part / 'summary.json').read_text())['cases'].items():
            merged[q] = dict(merged[q], reused_b0=row['B2'].get('reused_b0'), questions=row['B2'].get('questions'))
    for part in sorted(d for d in RUNS.iterdir() if d.is_dir()):
        for case in (x for x in part.iterdir() if x.name.isdigit()):
            f = case / 'B2' / 'classification.json'
            if f.exists():
                engine[case.name] = json.loads(f.read_text())['prediction']
                sources[case.name] = str(f.relative_to(ROOT))
    for q, v in merged.items():
        if q not in engine:
            assert v.get('reused_b0'), q
            engine[q] = b0[q]
            sources[q] = 'reused B0 (no B2 question): ' + str(B0_ENGINE.relative_to(ROOT))
        assert engine[q]['primary_failure'] == v['primary_failure'], q
    assert len(engine) == 235, len(engine)
    final, comp = {}, []
    for q in sorted(engine, key=int):
        r = rows[q]
        case = run.build_case_input({k: v for k, v in r.items() if k not in run.HUMAN_FIELDS})
        x = update(json.loads(json.dumps(engine[q])), C.anchor_label(case, assess_chunking_anchor(case)['documents']),
                   C.e2_evidence(case, found[q]))
        x.update(model='openai/gpt-5.6-luna', question_model=QMODEL, source_file=sources[q])
        final[q] = x
        H, P = {human[q]}, set(x['supported_failures'])
        comp.append(dict(case_id=q, model=x['model'], question_model=QMODEL, query_type=r.get('query_type'), human=[human[q]],
                         predicted=order(P), predicted_main=x['primary_failure'], main_correct=x['primary_failure'] == human[q],
                         correct=order(H & P), missed=order(H - P), extra=order(P - H),
                         b2_questions=merged[q].get('questions'), reused_b0=bool(merged[q].get('reused_b0'))))
    s = run.score(final, human, 'supported_failures')
    s.update(model='openai/gpt-5.6-luna', question_model=QMODEL, chunking_labels=C.POLICY)
    (OUT / 'metric').mkdir(parents=True, exist_ok=True)
    run.write(OUT / 'error_classification_DragonBall.json', final)
    run.write(OUT / 'comparison_DragonBall.json', comp)
    run.write(OUT / 'metric/DragonBall.json', s)
    run.write(OUT / 'summary.json', dict(
        model='openai/gpt-5.6-luna', question_model=QMODEL, condition='B2',
        about='All 235 Dragon Ball cases. Condition B0+B2 (B2-H v2 dynamic follow-up questions asked to the local Dragon Ball RAG), '
              'ESEC single-turn (ours_v2 settings) through the condition classifier, + E1/E2/E3 chunking step. 2026-12-18.',
        packets='question_generation_workflow/b2_hypothesis_probe/b2_packages/dragonball235_b2h_v2_r1 (PART B only + E6 fix compaction; no PART A)',
        raw_runs=str(RUNS.relative_to(ROOT)), reused_b0=sum(c['reused_b0'] for c in comp)))
    (OUT / 'metric/DragonBall.md').write_text(
        '# B2, Dragon Ball: main label vs human label (macro over human ∪ predicted labels)\n\n'
        '| Version | Main correct | Acc | Macro-P | Macro-R | Macro-F1 | Found anywhere |\n|---|---|---|---|---|---|---|\n'
        f"| With the E1/E2/E3 step (published) | {s['main_correct']}/{s['cases']} | {s['accuracy']:.3f} | {s['macro_precision']:.3f} | "
        f"{s['macro_recall']:.3f} | {s['macro_f1']:.3f} | {s['found_anywhere']}/{s['cases']} |\n")
    print(s['main_correct'], s['cases'], round(s['macro_f1'], 3), s['found_anywhere'])


if __name__ == '__main__':
    main()
