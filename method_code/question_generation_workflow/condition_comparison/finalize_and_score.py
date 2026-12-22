"""Helpers to finalize + score MESEC runs (build, merged, cost, score, technical_turns).
Moved 2026-12-23 from result/multi_turn/b2/compare_raptor_n_v2.py. Its main() is the original
B0 vs B2 (mtrag_gen_v2) on Raptor_N, same MESEC config (luna, claim batch 8). Free: no model calls.

1. B0 = raptor_n_b0_repeat18_r1 (8 turns) + raptor_n_b0_batch8_rest15_r1 (15 turns), merged.
2. B2 = raptor_n_b2genv2_r1 (23 turns).
3. Both finalized with --reuse and the SAME E9 PARTIAL / E12 coverage records (they read only the data row), taken
   from raptor_n_b2gen_final/final_checks.json (B0 records of raptor25_final + raptor_n_changed1).
4. Scored against the 2-of-3 human labels; compared on the turns both have: micro/macro, per-label TP/FP/FN,
   E14 per turn, per-turn label flips (toward / away from the human labels), technical errors, cost.
Human labels are used for scoring only. Refuses to overwrite its output folders.

  PYTHONPATH=. .venvs/ragchecker-official/bin/python -B question_generation_workflow/condition_comparison/finalize_and_score.py
  (paths can be changed with flags, e.g. to test on older runs)
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
MT = ROOT / 'result/multi_turn'
SCORED = [f'E{i}' for i in range(4, 17)]


def labels_of(pred):
    return sorted(set(pred['final_detection']['failures']) & set(SCORED))


def merged(runs):
    out = {}
    for r in runs:
        p = json.loads((r / 'predictions_by_query.json').read_text())
        dup = set(out) & set(p)
        if dup:
            raise SystemExit(f'turn in two runs: {sorted(dup)}')
        out.update(p)
    return out


def cost(runs):
    total = 0.0
    for r in runs:
        f = r / 'spending_usage.json'
        if f.exists():
            u = json.loads(f.read_text())
            total += float(u.get('reported_cost_usd') or 0)
    return round(total, 4)


def technical(runs):
    """Turns that did not run (execution_errors.json, e.g. budget reached), per source run."""
    n = {}
    for r in runs:
        f = r / 'execution_errors.json'
        if f.exists():
            e = json.loads(f.read_text())
            n[r.name] = sorted(e) if isinstance(e, dict) else e
    return n


def technical_turns(out):
    """Turns with technical (validation) errors inside the classifier, as counted by score.py."""
    return json.loads((out / 'score_final.json').read_text()).get('turns_with_technical_errors')


def build(name, runs, out, checks, data, labels):
    out.mkdir(parents=True)
    preds = merged(runs)
    (out / 'predictions_by_query.json').write_text(json.dumps(preds, indent=2, ensure_ascii=False))
    shutil.copy(checks, out / 'final_checks.json')
    (out / 'README.json').write_text(json.dumps(dict(
        what=name, sources=[str(r.relative_to(ROOT)) for r in runs], final_checks_from=str(checks.relative_to(ROOT)),
        turns=len(preds), cost_usd_runs=cost(runs), technical_error_files=technical(runs)), indent=2))
    env = dict(PYTHONPATH=str(ROOT))
    for cmd in (['-m', 'error_classification.ESEC.multi_turn.finalize', '--run', str(out), '--input', str(data), '--reuse'],
                ['-m', 'error_classification.ESEC.multi_turn.score', '--run', str(out), '--labels', str(labels),
                 '--predictions', 'predictions_final.json', '--tag', '_final']):
        subprocess.run([PY, '-B', *cmd], cwd=ROOT, env=env, check=True)
    return json.loads((out / 'predictions_final.json').read_text())


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3) if p + r else 0.0


def score(preds, human, ids):
    per = {l: dict(tp=0, fp=0, fn=0) for l in SCORED}
    for c in ids:
        p, h = set(labels_of(preds[c])), set(human[c])
        for l in SCORED:
            if l in p or l in h:
                per[l]['tp' if l in p and l in h else 'fp' if l in p else 'fn'] += 1
    tp, fp, fn = (sum(v[k] for v in per.values()) for k in ('tp', 'fp', 'fn'))
    macro = [prf(v['tp'], v['fp'], v['fn'])[2] for v in per.values()]
    return dict(micro=dict(zip(('precision', 'recall', 'f1'), prf(tp, fp, fn)), tp=tp, fp=fp, fn=fn),
                macro_f1_13=round(sum(macro) / len(macro), 3),
                per_label={l: dict(tp=v['tp'], fp=v['fp'], fn=v['fn']) for l, v in per.items()
                           if v['tp'] or v['fp'] or v['fn']})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--b0-runs', nargs='+', type=Path,
                    default=[MT / 'b0/runs/raptor_n_b0_repeat18_r1', MT / 'b0/runs/raptor_n_b0_batch8_rest15_r1'])
    ap.add_argument('--b2-runs', nargs='+', type=Path, default=[MT / 'b2/runs/raptor_n_b2genv2_r1'])
    ap.add_argument('--b0-out', type=Path, default=MT / 'b0/runs/raptor_n_b0_batch8_final')
    ap.add_argument('--b2-out', type=Path, default=MT / 'b2/runs/raptor_n_b2genv2_final')
    ap.add_argument('--checks', type=Path, default=MT / 'b2/runs/raptor_n_b2gen_final/final_checks.json')
    ap.add_argument('--data', type=Path, default=ROOT / 'dataset/Failure_data/Raptor.jsonl')
    ap.add_argument('--labels', type=Path, default=ROOT / 'dataset/final_annotate_result_n/final_annotation_Raptor_N.json')
    ap.add_argument('--output', type=Path, default=MT / 'b2/compare_raptor_n_b0_vs_b2v2.json')
    a = ap.parse_args()
    for p in (a.b0_out, a.b2_out, a.output):
        if p.exists():
            raise SystemExit(f'refusing to overwrite {p}')
    b0 = build('B0, MESEC batch 8', [p.resolve() for p in a.b0_runs], a.b0_out.resolve(), a.checks.resolve(),
               a.data.resolve(), a.labels.resolve())
    b2 = build('B2 mtrag_gen_v2 (lean finding v2 packets), MESEC batch 8', [p.resolve() for p in a.b2_runs],
               a.b2_out.resolve(), a.checks.resolve(), a.data.resolve(), a.labels.resolve())
    human = {c['case_id']: sorted(set(c['final_labels']) & set(SCORED))
             for c in json.loads(a.labels.read_text())['cases']}
    rows = [json.loads(l) for l in a.data.read_text(encoding='utf-8').split('\n') if l.strip()]
    ids = [r['case_id'] for r in rows if r['case_id'] in b0 and r['case_id'] in b2 and r['case_id'] in human]
    missing = dict(b0=[r['case_id'] for r in rows if r['case_id'] not in b0],
                   b2=[r['case_id'] for r in rows if r['case_id'] not in b2])
    turns, toward, away = [], 0, 0
    for c in ids:
        p0, p2, h = set(labels_of(b0[c])), set(labels_of(b2[c])), set(human[c])
        if p0 == p2:
            continue
        added, removed = sorted(p2 - p0), sorted(p0 - p2)
        good = sum(l in h for l in added) + sum(l not in h for l in removed)
        toward, away = toward + good, away + len(added) + len(removed) - good
        turns.append(dict(case_id=c, human=sorted(h), b0=sorted(p0), b2=sorted(p2), added_by_b2=added,
                          removed_by_b2=removed))
    e14 = [dict(case_id=c, human='E14' in human[c], b0='E14' in labels_of(b0[c]), b2='E14' in labels_of(b2[c]))
           for c in ids if 'E14' in human[c] or 'E14' in labels_of(b0[c]) or 'E14' in labels_of(b2[c])]
    result = dict(
        note='Development result (Raptor_N). Same MESEC config for both (luna, claim batch 8, same finalize records). '
             'Human labels used for scoring only.',
        turns_compared=len(ids), missing=missing,
        B0=score(b0, human, ids), B2=score(b2, human, ids),
        flips=dict(turns_changed=len(turns), label_changes_toward_human=toward, label_changes_away_from_human=away,
                   turns=turns),
        E14_turns=e14,
        cost_usd=dict(B0=cost(a.b0_runs), B2=cost(a.b2_runs)),
        turns_not_run=dict(B0=technical(a.b0_runs), B2=technical(a.b2_runs)),
        turns_with_technical_errors=dict(B0=technical_turns(a.b0_out), B2=technical_turns(a.b2_out)))
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    s0, s2 = result['B0'], result['B2']
    print(f"turns {len(ids)} (missing {missing}) | micro F1 B0 {s0['micro']['f1']} vs B2 {s2['micro']['f1']} | "
          f"macro B0 {s0['macro_f1_13']} vs B2 {s2['macro_f1_13']} | flips toward {toward} / away {away} | "
          f"E14 tp B0 {s0['per_label'].get('E14', {}).get('tp', 0)} B2 {s2['per_label'].get('E14', {}).get('tp', 0)}")


if __name__ == '__main__':
    main()
