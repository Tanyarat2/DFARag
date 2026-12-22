"""MESEC B0 and B0+B1 on all RAG_N turns with the classifier model of the teammate's B1 (2026-12-16, user).

The classifier model = the model that wrote the B1 subquestions:
  luna: openai/gpt-6-luna, reasoning effort high, OpenRouter Batch API (half price), B1 = <RAG>_N/luna
  qwen: qwen/qwen3-32b, normal calls (OpenRouter has no batch for it), B1 = <RAG>_N/qwen
Same MESEC as the published results (run_long_output: output limit 16,000, claim batch 8, the normal B1 advisory
block; no turn prompt). Results: result/error_classification_new/{b0,b1}/multi_turn/<model>/ with the same file names as
result/error_classification/.

  PY=.venvs/ragchecker-official/bin/python
  $PY -B question_generation_workflow/condition_comparison/new_model_mtrag.py packets             # free: qwen B1 packets
  $PY -B question_generation_workflow/condition_comparison/new_model_mtrag.py plan --model luna   # free: plan.json (one job per turn)
  GO="<user's words>" $PY -B ... run --model luna     # paid, batch: needs approval_<model>.json approved + GO
  GO="<user's words>" $PY -B ... run --model qwen     # paid, normal calls
  GO="<user's words>" $PY -B ... final --model luna   # merge parts; B0 E9-PARTIAL/E12 checks with the same model (paid,
                                                      # small); B1 reuses B0's records; score; publish
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from compare_raptor_n_conditions import V  # noqa: E402

PY = sys.executable
RAGS = ('Raptor', 'HippoRag', 'Vector', 'SelfRAG')
CONDS = ('b0', 'b1')
OUT = ROOT / 'result/error_classification_new'
WORK = OUT / 'work'
PACKETS = ROOT / 'question_generation_workflow/b1_xie_method/b1_packages'
MODELS = {
    # luna: batch first (2026-12-16); 2026-12-17 switched to normal calls (user: batch took 6-9 h per step), same one-turn
    # parts, so each part reuses the replies the batch already returned (--reuse-cache-from)
    'luna': dict(id='openai/gpt-6-luna', effort='high', batch=False, price_in=0.05e-6, price_out=0.25e-6, turns_per_part=1, parallel=12),   # 6: new account = 20 requests/min for gpt-6-luna (2026-12-17)
    'qwen': dict(id='qwen/qwen3-32b', effort=None, batch=False, turns_per_part=4, parallel=20),
}
# Rewrite HIDDEN as in all published results (user, 2026-12-16, final: "do not send the rewrite ... do like we do
# before"). True would add MESEC --show-rewrite (not used).
SHOW_REWRITE = False
TURN_BUDGET = 0.6          # per-job spending guard (one turn costs about $0.01-0.13 with gpt-5.6-luna)
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, ensure_ascii=False))


def data(r):
    return ROOT / ('dataset/Failure_data/Raptor.jsonl' if r == 'Raptor' else f'result/multi_turn/b0/inputs_rag_n/{r}_genhist.jsonl')


def sidecar(r):
    l = r.lower()
    return ROOT / 'error_classification/ESEC/multi_turn' / (f'raptor/history_evidence_raptor_n.json' if r == 'Raptor'
                                                           else f'{l}/history_evidence_{l}_n_genhist.json')


def labels(r):
    return ROOT / f'dataset/final_annotate_result_n/final_annotation_{r}_N.json'


def packets(r, model):
    return PACKETS / (f'mtrag_{r.lower()}_n' + ('' if model == 'luna' else f'_{model}')) / 'b1_packets.json'


def ids(r):
    return [json.loads(l)['case_id'] for l in data(r).read_text(encoding='utf-8').splitlines() if l.strip()]


def argv(r, cond, model, case_ids):
    a = ['--claim-batch-size', '8', '--case-ids', *case_ids, '--input', str(data(r)), '--history-evidence', str(sidecar(r)),
         '--answerability-tasks', str(ROOT / 'dataset/mtrag_reference/generation_tasks/reference.jsonl'),
         '--model', MODELS[model]['id'], '--api-base-url', 'https://openrouter.ai/api/v1', '--api-key-env', 'JEV_API_KEY',
         '--temperature-policy', 'send', '--spend-budget-usd', str(TURN_BUDGET * len(case_ids))]
    if SHOW_REWRITE:
        a.append('--show-rewrite')
    if cond == 'b1':
        a += ['--condition', 'B1', '--condition-evidence', str(packets(r, model))]
    return a


def parts(model):
    """[(cond, rag, name, case_ids)]: one turn per part in batch mode, a few turns per part otherwise."""
    size = MODELS[model]['turns_per_part']
    out = []
    for r in RAGS:
        t = ids(r)
        for cond in CONDS:
            for k in range(0, len(t), size):
                out.append((cond, r, f'{cond}_{r}_{k // size:03d}', t[k:k + size]))
    return out


def part_dir(model, name):
    return WORK / model / 'parts' / name


def done(folder, case_ids):
    f = folder / 'predictions_by_query.json'
    return f.exists() and set(case_ids) <= set(load(f))


def approval(model):
    f = Path(__file__).with_name(f'approval_new_model_{model}.json')
    a = load(f) if f.exists() else {}
    if a.get('status') != 'approved' or not a.get('budget_usd'):
        raise SystemExit(f'{f.name} is not approved')
    if not os.environ.get('GO'):
        raise SystemExit('paid: set GO="<the user\'s words>"')
    return a


def cmd_packets(_):
    for r in RAGS:
        out = packets(r, 'qwen').parent
        if (out / 'b1_packets.json').exists():
            print('exists', out); continue
        subprocess.run([PY, '-B', 'question_generation_workflow/b1_xie_method/build_b1_packages_mtrag.py', '--rag', r, '--model', 'qwen',
                        '--data', str(data(r)), '--output', str(out)], cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
        p = load(out / 'b1_packets.json')
        assert set(p) == set(ids(r)), r
        print(r, len(p), 'qwen packets')


def cmd_plan(a):
    m = MODELS[a.model]
    if not m['batch']:
        raise SystemExit('plan.json is for batch mode only (luna batch plan: kept in work/luna/plan.json)')
    jobs = [dict(name=n, output=str(part_dir(a.model, n)), argv=argv(r, c, a.model, i)) for c, r, n, i in parts(a.model)]
    plan = dict(approval=dict(status='see approval file'), queue=str(WORK / a.model / 'queue'), model=m['id'],
                price_in=m['price_in'], price_out=m['price_out'], reasoning_effort=m['effort'], show_rewrite=SHOW_REWRITE, jobs=jobs)
    dump(WORK / a.model / 'plan.json', plan)
    print(len(jobs), 'jobs;', {c: sum(1 for j in parts(a.model) if j[0] == c) for c in CONDS})


def cmd_run(a):
    ok = approval(a.model)
    m = MODELS[a.model]
    if m['batch']:
        plan = load(WORK / a.model / 'plan.json')
        plan['approval'] = dict(status='approved', approved_by=ok['approved_by'], budget_usd=ok['budget_usd'], user_words=os.environ['GO'])
        # skip finished turns and turns whose folder exists (running elsewhere, e.g. the 2-turn test, or stopped: check by hand)
        skipped = [j['name'] for j in plan['jobs'] if Path(j['output']).exists()]
        plan['jobs'] = [j for j in plan['jobs'] if not Path(j['output']).exists()]
        print('skipped (folder exists):', skipped, flush=True)
        f = WORK / a.model / 'plan_running.json'
        dump(f, plan)
        print(len(plan['jobs']), 'jobs to run', flush=True)
        os.execv(PY, [PY, '-B', '-W', 'ignore', '-m', 'error_classification.ESEC.multi_turn.run_batch', '--plan', str(f), '--execute'])
    # normal calls: a few parts at a time, each part a run_open_model process
    any_done = lambda n, i: any(d.is_dir() and done(d, i) for d in part_dir(a.model, n).parent.glob(n + '*'))
    todo = [p for p in parts(a.model) if not any_done(p[2], p[3])]
    if getattr(a, 'only', None):
        todo = [p for p in todo if p[0] == a.only]
    spent = lambda: sum(float(load(f).get('reported_cost_usd') or 0) for f in (WORK / a.model / 'parts').glob('*/spending_usage.json'))
    running, logs = {}, WORK / a.model / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    print(len(todo), 'parts to run', flush=True)
    while todo or running:
        for n, p in list(running.items()):
            if p.poll() is not None:
                print(time.strftime('%H:%M:%S'), n, 'exit', p.returncode, f'spent ${spent():.3f}', flush=True)
                del running[n]
        while todo and len(running) < m['parallel']:
            if spent() >= ok['budget_usd']:
                raise SystemExit(f'budget ${ok["budget_usd"]} reached; nothing new started')
            c, r, n, i = todo.pop(0)
            out = part_dir(a.model, n)
            # qwen: every call to siliconflow (2026-12-17, user: other providers omitted the cost -> SpendingError)
            # a response that still lacks the cost: estimate it from tokens at ~2x SiliconFlow's price (0.14 / 0.57 per M)
            extra = (['--provider', 'siliconflow', '--estimate-missing-cost', '3e-7,1.2e-6'] if a.model == 'qwen'
                     else ['--reasoning-effort', m['effort'], '--estimate-missing-cost', '2e-7,1e-6'])
            if out.exists():      # a stopped earlier try: keep it, use a new folder, reuse the saved replies of the latest try (free)
                size = lambda d: sum(f.stat().st_size for f in (d / 'case_caches').glob('*.json'))
                tries = sorted((d for d in out.parent.glob(n + '*') if (d / 'classifier_inputs.json').exists()), key=lambda d: (size(d), d.stat().st_mtime))
                extra += ['--reuse-cache-from', str(tries[-1] if tries else out)]
                out = out.with_name(f'{n}_retry{time.strftime("%H%M%S")}')
            with open(logs / f'{n}.log', 'a') as log:
                runner = 'run_open_model' if a.model == 'qwen' else 'run_long_output'
                running[n] = subprocess.Popen([PY, '-B', '-W', 'ignore', '-m', f'error_classification.ESEC.multi_turn.{runner}',
                                               *argv(r, c, a.model, i), *extra, '--output', str(out), '--execute'],
                                              cwd=ROOT, stdout=log, stderr=log, env=dict(os.environ, PYTHONPATH=str(ROOT)))
        time.sleep(5)
    print('DONE, spent', round(spent(), 4), flush=True)


def finished(model, cond, r):
    """Part folders of one condition and RAG, one per turn (a retry folder replaces a stopped try)."""
    out = []
    for c, rr, n, i in parts(model):
        if c == cond and rr == r:
            ok = [d for d in sorted(part_dir(model, n).parent.glob(n + '*')) if d.is_dir() and done(d, i)]
            if not ok:
                raise SystemExit(f'{n} not finished')
            out.append(ok[-1].resolve())
    return out


def cmd_final(a):
    m = MODELS[a.model]
    names = {'error_classification_{r}_N.json': 'predictions_final.json', 'comparison_{r}_N.json': 'comparison_final.json',
             'metric/{r}_N.json': 'score_final.json'}
    for r in RAGS:
        b0 = None
        for cond in CONDS:
            pub = OUT / cond / 'multi_turn' / a.model
            dst = pub / 'runs' / f'{r.lower()}_n_{cond}_final'
            if not dst.exists():
                src = finished(a.model, cond, r)
                if cond == 'b0':        # E9 PARTIAL / E12 checks read only the data row: run once (B0), reuse for B1
                    approval(a.model)
                    dst.mkdir(parents=True)
                    dump(dst / 'predictions_by_query.json', V.merged(src))
                    subprocess.run([PY, '-B', '-m', 'error_classification.ESEC.multi_turn.finalize', '--run', str(dst), '--input', str(data(r)),
                                    '--execute', '--model', m['id'], '--max-output-tokens', '16000', '--budget-usd', '1.0',
                                    *(['--reasoning-effort', m['effort']] if m['effort'] else [])],
                                   cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
                    subprocess.run([PY, '-B', '-m', 'error_classification.ESEC.multi_turn.score', '--run', str(dst), '--labels', str(labels(r)),
                                    '--predictions', 'predictions_final.json', '--tag', '_final'], cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
                    dump(dst / 'README.json', dict(what=f'MESEC B0, {m["id"]} effort {m["effort"]}', sources=[str(s.relative_to(ROOT)) for s in src],
                                                   turns=len(load(dst / 'predictions_by_query.json')), cost_usd_runs=V.cost(src)))
                else:
                    with tempfile.TemporaryDirectory(dir=WORK) as t:
                        checks = Path(t).resolve() / 'final_checks.json'
                        shutil.copy(b0 / 'final_checks.json', checks)
                        V.build(f'MESEC B1 ({a.model} subquestions), {m["id"]} effort {m["effort"]}, same E9/E12 records as B0',
                                src, dst.resolve(), checks, data(r).resolve(), labels(r).resolve())
            if cond == 'b0':
                b0 = dst
            (pub / 'metric').mkdir(parents=True, exist_ok=True)
            for to, frm in names.items():
                f = pub / to.format(r=r)
                if not f.exists():
                    shutil.copy(dst / frm, f)
            print(r, cond, load(dst / 'score_final.json').get('micro'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('packets', 'plan', 'run', 'final'))
    ap.add_argument('--model', choices=MODELS, default='luna')
    ap.add_argument('--only', choices=CONDS, help='run: only this condition (b0 or b1)')
    a = ap.parse_args()
    dict(packets=cmd_packets, plan=cmd_plan, run=cmd_run, final=cmd_final)[a.cmd](a)


if __name__ == '__main__':
    main()
