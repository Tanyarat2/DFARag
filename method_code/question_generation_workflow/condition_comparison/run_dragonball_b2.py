"""Dragon Ball B0+B2 with the condition classifier, all 235 cases (user go 2026-12-18). B0 reused (byte-identical
prompts), only B2 is paid. Parts run in parallel (separate outputs, merged by `merge`).

  GO="..." python3 run_dragonball_b2.py run --packets <b2 packet folder>
  python3 run_dragonball_b2.py merge
"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
C = ROOT / 'result/error_classification_other/condition_comparison'
OUT = C / 'dragonball235_b2h_r1'
APPROVAL = Path(__file__).resolve().parent / 'approval.json'
SPLIT = json.loads((ROOT / 'dataset/singleturn/splits/dragonball_split_v1.json').read_text())
B0 = {'tuning': C / 'tuning50_v8_1_r1', 'held_out': C / 'heldout185_b0_from_ours_v2_r1'}
PARTS = {'tuning': 2, 'held_out': 5}
BUDGET = {'tuning': 1.0, 'held_out': 1.3}
PY = str(ROOT / '.venvs/ragchecker-official/bin/python')


def approve(split):
    a = json.loads(APPROVAL.read_text())
    hist = a.pop('history', [])
    if a.get('status') == 'approved':
        a['status'] = 'used'
    new = dict(status='approved', approved_by=f'user (2026-12-18: "{os.environ["GO"]}")', approved_at='2026-12-18',
               split=split, model='openai/gpt-5.6-luna', budget_usd=BUDGET[split], methods_frozen=True,
               note=f'Dragon Ball B0+B2 (B2-H v2, run dragonball235_b2h_v2_r1), {PARTS[split]} parallel parts, '
                    f'budget per part; B0 reused from {B0[split].name}. Total Dragon Ball B2 est. ~$10.',
               history=[a] + hist)
    APPROVAL.write_text(json.dumps(new, indent=1, ensure_ascii=False))


def run(packets, splits):
    OUT.mkdir(exist_ok=True)
    procs = []
    for split in splits:
        ids = [str(c) for c in (SPLIT['development'] + SPLIT['practice'] if split == 'tuning' else SPLIT['held_out'])]
        approve(split)
        n = PARTS[split]
        for i in range(n):
            part = ids[i::n]
            out = OUT / f'{split}_{i}'
            log = open(str(out) + '.log', 'w')
            procs.append(subprocess.Popen([PY, '-B', 'question_generation_workflow/condition_comparison/classify_gated.py', '--mode', 'execute',
                                           '--b2', str(packets), '--b0-from', str(B0[split]), '--split', split, '--cases', ','.join(part),
                                           '--budget-usd', str(BUDGET[split]), '--output', str(out)],
                                          cwd=ROOT, stdout=log, stderr=log,
                                          env=dict(os.environ, RATE_GATE_FILE=str(OUT / 'rate_gate.json'), RATE_GATE_RPM='18')))
        time.sleep(60)   # each part reads approval.json at start
    for p in procs:
        p.wait()
    print('exit codes', [p.returncode for p in procs])


def merge():
    b0, b2, cost = {}, {}, 0.0
    for d in sorted(x for x in OUT.iterdir() if x.is_dir()):
        b0.update(json.loads((d / 'predictions_B0.json').read_text()))
        b2.update(json.loads((d / 'predictions_B2.json').read_text()))
        s = json.loads((d / 'summary.json').read_text())
        cost += float((s.get('spending') or {}).get('reported_usd') or 0)
    (OUT / 'predictions_B0.json').write_text(json.dumps(b0, indent=2, ensure_ascii=False))
    (OUT / 'predictions_B2.json').write_text(json.dumps(b2, indent=2, ensure_ascii=False))
    (OUT / 'summary.json').write_text(json.dumps(dict(what='Dragon Ball B0+B2 (B2-H v2), 235 cases, merged parts',
                                                     cases_b0=len(b0), cases_b2=len(b2), cost_usd=round(cost, 4),
                                                     model='openai/gpt-5.6-luna'), indent=2))
    print(len(b0), len(b2), round(cost, 3))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        if not os.environ.get('GO'):
            sys.exit('GO="<user words>" required')
        run(Path(sys.argv[sys.argv.index('--packets') + 1]).resolve(),
            sys.argv[sys.argv.index('--split') + 1].split(',') if '--split' in sys.argv else ('tuning', 'held_out'))
    else:
        merge()
