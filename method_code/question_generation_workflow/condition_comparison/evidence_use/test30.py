"""MESEC --evidence-use test on the 30 rerun30 turns, gpt-6-luna, B1 + B2 (plan: result/multi_turn/evidence_use/test30/PLAN.md).
  GO="<user words>" python3 test30.py run      (paid; approval.json; one turn per job, 8 in parallel, shared rate gate)
  python3 test30.py score                      (free)
"""
import json, os, re, subprocess, sys, time, random
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT)]
import new_model_mtrag as N          # noqa: E402
import new_model_b2 as B             # noqa: E402
from compare_raptor_n_conditions import V  # noqa: E402
OUT = ROOT / 'result/multi_turn/evidence_use/test30'
# EU_SET=75: the 75 confirmation turns (2026-12-18, user: 'run B1 and B2 on 75 turns'); the 30 already-run parts are reused, not rerun
SET = os.environ.get('EU_SET', '30')
# EU_SET=all: all 284 RAG_N turns (2026-12-19, user: 'ok run b1 b2 on the 209 turns'); the 75 already-run turns are reused
CASES = ({r: N.ids(r) for r in N.RAGS} if SET == 'all' else
         json.loads((ROOT / ('result/multi_turn/b2/confirm75/cases.json' if SET == '75' else 'result/multi_turn/b2/rerun30/cases.json')).read_text()))
FINAL = 'final' if SET == '30' else 'final' + SET
RESULT = 'result.json' if SET == '30' else f'result{SET}.json'
PAR = 8
load = N.load


def jobs():
    rd = B.ready('luna')
    out = []
    for r, cids in CASES.items():
        for c in cids:
            for cond in ('b1', 'b2'):
                a = N.argv(r, 'b0', 'luna', [c])
                if cond == 'b1':
                    a += ['--condition', 'B1', '--condition-evidence', str(N.packets(r, 'luna'))]
                else:
                    # a turn with no B2 packet (QG failed) gets its RAG's packet file without its own packet = B0, as published
                    lean = rd[c][1] if c in rd else next(v[1] for v in rd.values() if v[0] == r)
                    a += ['--condition', 'B2', '--condition-evidence', str(lean)]
                out.append((cond, r, c, a + ['--evidence-use', '--reasoning-effort', 'high', '--estimate-missing-cost', '2e-7,1e-6']))
    return out


def part(cond, c):
    return OUT / 'parts' / (cond + '_' + re.sub(r'[^A-Za-z0-9]', '_', c))


def spent():
    return sum(float(load(f).get('reported_cost_usd') or 0) for f in (OUT / 'parts').glob('*/spending_usage.json'))


def run():
    ok = load(HERE / 'approval.json')
    assert ok['status'] == 'approved' and os.environ.get('GO'), 'approval + GO needed'
    todo = [j for j in jobs() if not (part(j[0], j[2]) / 'predictions_by_query.json').exists()]
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), RATE_GATE_FILE=str(OUT / 'rate_gate.json'), RATE_GATE_RPM='18')
    running = {}
    print(len(todo), 'jobs', flush=True)
    while todo or running:
        for k, p in list(running.items()):
            if p.poll() is not None:
                print(time.strftime('%H:%M:%S'), k, 'exit', p.returncode, f'spent ${spent():.3f}', flush=True)
                del running[k]
        while todo and len(running) < PAR:
            if spent() >= ok['budget_usd'] - 0.2:
                todo = []
                print('budget nearly reached; nothing new started', flush=True)
                break
            cond, r, c, a = todo.pop(0)
            out = part(cond, c)
            if out.exists():
                out = out.with_name(out.name + time.strftime('_retry%H%M%S'))
            log = open(OUT / 'logs' / (out.name + '.log'), 'a')
            running[out.name] = subprocess.Popen([str(ROOT / '.venvs/ragchecker-official/bin/python'), '-B', '-W', 'ignore', '-m', 'error_classification.ESEC.multi_turn.run_long_output',
                                                  *a, '--output', str(out), '--execute'], cwd=ROOT, stdout=log, stderr=log, env=env)
        time.sleep(5)
    print('DONE spent', round(spent(), 4), flush=True)


def final():
    """Per condition and RAG: merge parts, finalize with the published gpt-6-luna B0 final's E9/E12 records, score."""
    import tempfile, shutil
    for cond in ('b1', 'b2'):
        for r, cids in CASES.items():
            dst = OUT / FINAL / f'{cond}_{r.lower()}'
            if dst.exists():
                continue
            runs = []
            for c in cids:
                ds = sorted(d for d in (OUT / 'parts').glob(part(cond, c).name + '*') if (d / 'predictions_by_query.json').exists()
                            and c in load(d / 'predictions_by_query.json'))
                assert ds, (cond, c)
                runs.append(ds[-1].resolve())
            b0 = N.OUT / 'b0/multi_turn/luna/runs' / f'{r.lower()}_n_b0_final'
            with tempfile.TemporaryDirectory(dir=OUT) as t:
                ch = Path(t).resolve() / 'final_checks.json'
                shutil.copy(b0 / 'final_checks.json', ch)
                V.build(f'MESEC {cond.upper()} --evidence-use, gpt-6-luna', runs, dst.resolve(), ch, N.data(r).resolve(), N.labels(r).resolve())


L = [f'E{i}' for i in range(4, 17)]


def sc(rows):
    tp = fp = fn = 0
    per = {l: [0, 0, 0] for l in L}
    for h, p in rows:
        tp += len(h & p); fp += len(p - h); fn += len(h - p)
        for l in L:
            per[l][0] += l in h & p; per[l][1] += l in p - h; per[l][2] += l in h - p
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    mf = lambda a, b, c: 2 * a / (2 * a + b + c) if a else 0
    mp = sum(a / (a + b) if a + b else 0 for a, b, c in per.values()) / 13
    mr = sum(a / (a + c) if a + c else 0 for a, b, c in per.values()) / 13
    return dict(P=P, R=R, F=2 * P * R / (P + R) if P + R else 0, mP=mp, mR=mr, mF=sum(mf(*v) for v in per.values()) / 13, tp=tp, fp=fp, fn=fn)


BROAD = r'(?i)(used|diagnostics?|see|checked)\s+(item\s+)?(d|s|q|p)\d+\b'   # added after a pasted review: the strict pattern missed 'diagnostics d1 and d2 were checked'


def used_ids(cond, c, pat=r'used [a-zA-Z]{1,2}\d'):
    """Turn-level: does any reply of the classifier name a diagnostic item as used?"""
    for d in (OUT / 'parts').glob(part(cond, c).name + '*'):
        for f in list(d.glob('case_caches/*.json')) + list(d.glob('request_checkpoints/*.jsonl')):
            t = f.read_text(errors='ignore')
            if re.search(pat, re.sub(r'(?i)diagnostics: none used', '', t)):
                return True
    return False


def score():
    final()
    ids = [c for v in CASES.values() for c in v]
    rows = {}
    for cond in ('b0', 'b1', 'b2'):
        rows[cond + '_old'] = {}
        for r in CASES:
            for x in load(N.OUT / f'{cond}/multi_turn/luna/comparison_{r}_N.json'):
                rows[cond + '_old'][x['case_id']] = (set(x['human']) & set(L), set(x['predicted']) & set(L))
    for cond in ('b1', 'b2'):
        rows[cond + '_new'] = {}
        for r in CASES:
            for x in load(OUT / FINAL / f'{cond}_{r.lower()}' / 'comparison_final.json'):
                rows[cond + '_new'][x['case_id']] = (set(x['human']) & set(L), set(x['predicted']) & set(L))
    ids = [i for i in ids if all(i in v for v in rows.values())]   # unscored turns (no human failure) are absent from comparison files
    res = {k: sc([v[i] for i in ids]) for k, v in rows.items()}

    def diff(a, b):
        random.seed(5); bs = []
        for _ in range(2000):
            k = [random.choice(ids) for _ in ids]
            bs.append(sc([rows[a][i] for i in k])['F'] - sc([rows[b][i] for i in k])['F'])
        bs.sort()
        tw = aw = 0
        for i in ids:
            h, x, y = rows[a][i][0], rows[b][i][1], rows[a][i][1]
            for l in x ^ y:
                if (l in y) == (l in h): tw += 1
                else: aw += 1
        return dict(diff=res[a]['F'] - res[b]['F'], lo=bs[50], hi=bs[1949], toward=tw, away=aw)
    comps = {f'{a} vs {b}': diff(a, b) for a, b in (('b2_new', 'b2_old'), ('b1_new', 'b1_old'), ('b2_new', 'b1_new'), ('b2_new', 'b0_old'), ('b1_new', 'b0_old'))}
    rd = B.ready('luna')
    with_packet = [c for c in ids if c in rd]
    use = {cond: sum(used_ids(cond, c) for c in ids) for cond in ('b1', 'b2')}
    use_broad = {cond: sum(used_ids(cond, c, BROAD) for c in ids) for cond in ('b1', 'b2')}
    c = comps['b2_new vs b2_old']
    rule = dict(r1=c['diff'] > 0, r2=c['toward'] > c['away'], r3=use['b2'] >= 0.3 * len(with_packet))
    out = dict(scores=res, comparisons=comps, evidence_named_used_turns=use, evidence_named_broad=use_broad, b2_turns_with_packet=len(with_packet), rule=rule,
               passed=all(rule.values()), cost_usd=round(spent(), 4))
    (OUT / RESULT).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    dict(run=run, score=score)[sys.argv[1]]()
