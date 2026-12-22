"""B0 / B1 / B2 on Raptor_N (23 turns), same MESEC config and same finalize records. Free: no model calls.

  --finalize NAME RUN OUT   finalize (--reuse) + score a raw MESEC run into a new folder OUT
  --compare OUT.json NAME=FINAL_DIR ...   the first one is the baseline for the label flips
Human labels are used for scoring only. Never overwrites.
"""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('v2', ROOT / 'question_generation_workflow/condition_comparison/finalize_and_score.py')
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
DATA = ROOT / 'dataset/Failure_data/Raptor.jsonl'
LABELS = ROOT / 'dataset/final_annotate_result_n/final_annotation_Raptor_N.json'
CHECKS = ROOT / 'result/multi_turn/b2/runs/raptor_n_b2gen_final/final_checks.json'


def flips(a, b, human, ids):
    toward = away = changed = 0
    turns = []
    for c in ids:
        p, q, h = set(V.labels_of(a[c])), set(V.labels_of(b[c])), set(human[c])
        if p != q:
            good = sum(l in h for l in q - p) + sum(l not in h for l in p - q)
            toward, away, changed = toward + good, away + len(p ^ q) - good, changed + 1
            turns.append(dict(case_id=c, human=sorted(h), before=sorted(p), after=sorted(q)))
    return dict(turns_changed=changed, toward_human=toward, away_from_human=away, turns=turns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--finalize', nargs=3, metavar=('NAME', 'RUN', 'OUT'))
    ap.add_argument('--compare', nargs='+')
    a = ap.parse_args()
    if a.finalize:
        name, run, out = a.finalize
        V.build(name, [Path(run).resolve()], Path(out).resolve(), CHECKS, DATA, LABELS)
    if a.compare:
        target = Path(a.compare[0])
        if target.exists():
            raise SystemExit(f'refusing to overwrite {target}')
        dirs = dict(x.split('=', 1) for x in a.compare[1:])
        preds = {n: json.loads((Path(d) / 'predictions_final.json').read_text()) for n, d in dirs.items()}
        human = {c['case_id']: sorted(set(c['final_labels']) & set(V.SCORED)) for c in json.loads(LABELS.read_text())['cases']}
        ids = [json.loads(l)['case_id'] for l in DATA.read_text(encoding='utf-8').split('\n') if l.strip()]
        for n, p in preds.items():
            if set(p) != set(ids):
                raise SystemExit(f'{n}: turns differ from the data file')
        names = list(preds)
        scores = {n: dict(V.score(p, human, ids), technical_error_turns=V.technical_turns(Path(dirs[n]))) for n, p in preds.items()}
        fl = {f'{x} -> {y}': flips(preds[x], preds[y], human, ids) for i, x in enumerate(names) for y in names[i + 1:]}
        target.write_text(json.dumps(dict(turns=len(ids), final_dirs=dirs, scores=scores, flips=fl), indent=2))
        for n, s in scores.items():
            print(n, s['micro'], 'macro', s['macro_f1_13'], 'tech', s['technical_error_turns'], s['per_label'])
        for k, f in fl.items():
            print(k, {x: f[x] for x in ('turns_changed', 'toward_human', 'away_from_human')})


if __name__ == '__main__':
    main()
