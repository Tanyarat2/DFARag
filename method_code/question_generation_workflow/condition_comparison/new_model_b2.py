"""MESEC B0+B2 with the new models, started while B2 QG v10 is still running (2026-12-17, user: "yes start running all 5
in screen"; "make all method run the same time ... no need to wait").

Loop: every few minutes, for each model (luna = openai/gpt-6-luna effort high, qwen = qwen/qwen3-32b) and RAG:
  - QG folders result/multi_turn/b2/new_model_qg/<model>/<rag>_v10_qg_p* that have FINISHED (summary.json written and no
    run_mtrag process writing to them) get their packets built once (to_b2_packets + lean_mtrag --finding v2 --evidence v7,
    the same as the published B2 v8 runs);
  - every turn whose decision.json exists in such a folder (latest folder wins) gets one MESEC B2 part with that packet
    file (a turn without a usable probe has no packet: MESEC classifies it like B0, as in confirm75).
Same MESEC options as new_model_mtrag.py (claim batch 8, output limit 16,000, rewrite hidden). Parts:
result/error_classification_new/work/<model>/parts_b2/<name>; a failed part is retried with the saved replies.

  GO="<user's words>" $PY -B question_generation_workflow/condition_comparison/new_model_b2.py run --model luna
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import new_model_mtrag as N  # noqa: E402

ROOT, PY = N.ROOT, N.PY
QG = ROOT / 'result/multi_turn/b2/new_model_qg'
QDIR = ROOT / 'question_generation_workflow/b2_hypothesis_probe'
PARALLEL = {'luna': 6, 'qwen': 10}
load = N.load


def approval(model):
    f = Path(__file__).with_name(f'approval_new_model_b2_{model}.json')
    a = load(f) if f.exists() else {}
    if a.get('status') != 'approved' or not a.get('budget_usd') or not os.environ.get('GO'):
        raise SystemExit(f'{f.name} not approved or GO missing')
    return a


def writing(folder):
    out = subprocess.run(['pgrep', '-af', 'run_mtrag.py'], capture_output=True, text=True).stdout
    return any(f'--output {folder} ' in line + ' ' for line in out.splitlines())     # exact folder (_p is a prefix of _p2)


def packets(folder, r):
    """Lean packets of a finished QG folder (built once)."""
    lean = folder / 'b2_packets_lean_v7evidence.json'
    if lean.exists():
        return lean
    if not (folder / 'summary.json').exists() or writing(folder) or not (folder / 'requests.jsonl').exists():
        return None
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT / "question_generation_workflow"}')
    log = open(folder.with_suffix('.packets.log'), 'a')
    for a in ([str(ROOT / 'question_generation_workflow/mtrag_probe_io/to_b2_packets.py'), '--requests', str(folder / 'requests.jsonl'),
               '--responses', str(folder / 'responses.jsonl'), '--data', str(ROOT / f'dataset/Failure_data/{r}.jsonl'),
               '--output', str(folder / 'b2_packets.json')],
              None,
              [str(QDIR / 'lean_mtrag.py'), '--packets', str(folder / 'b2_packets_done.json'), '--run', str(folder),
               '--output', str(lean), '--finding', 'v2', '--evidence', 'v7']):
        if a is None:     # keep only turns whose QG finished (decision.json); lean_mtrag reads it
            raw = load(folder / 'b2_packets.json')
            N.dump(folder / 'b2_packets_done.json', {c: v for c, v in raw.items() if (folder / c / 'decision.json').exists()})
            continue
        if subprocess.run([PY, '-B', *a], cwd=ROOT, env=env, stdout=log, stderr=log).returncode:
            print('packet build failed', folder, flush=True)
            return None
    return lean


def ready(model):
    """{case_id: (rag, lean packets file)} of turns whose QG is done in a finished folder."""
    out = {}
    for r in N.RAGS:
        for folder in sorted(QG.glob(f'{model}/{r.lower()}_v10_qg_p*'), key=lambda d: d.name):
            if not folder.is_dir():
                continue
            lean = packets(folder, r)
            if lean is None:
                continue
            for c in N.ids(r):
                if (folder / c / 'decision.json').exists():
                    out[c] = (r, lean)        # later folder (p2, p3) wins
    return out


def part_dir(model, cid):
    return N.WORK / model / 'parts_b2' / ('b2_' + cid.replace(':', '_').replace('#', '_'))


def cmd_run(a):
    ok = approval(a.model)
    m = N.MODELS[a.model]
    spent = lambda: sum(float(load(f).get('reported_cost_usd') or 0) for f in (N.WORK / a.model / 'parts_b2').glob('*/spending_usage.json'))
    tries, running, logs = {}, {}, N.WORK / a.model / 'logs_b2'
    logs.mkdir(parents=True, exist_ok=True)
    last_scan, todo = 0, []
    while True:
        for c, p in list(running.items()):
            if p.poll() is not None:
                print(time.strftime('%H:%M:%S'), c, 'exit', p.returncode, f'spent ${spent():.3f}', flush=True)
                del running[c]
        if time.time() - last_scan > (300 if (todo or running) else 120):
            rd = ready(a.model)
            todo = [(c, r, lean) for c, (r, lean) in rd.items() if c not in running and tries.get(c, 0) < 3
                    and not any(d.is_dir() and N.done(d, [c]) for d in part_dir(a.model, c).parent.glob(part_dir(a.model, c).name + '*'))]
            last_scan = time.time()
            total = sum(len(N.ids(r)) for r in N.RAGS)
            print(time.strftime('%H:%M:%S'), f'QG ready {len(rd)}/{total}, B2 to run {len(todo)}, running {len(running)}', flush=True)
            if not todo and not running and len(rd) == total:
                break
        while todo and len(running) < PARALLEL[a.model]:
            if spent() >= ok['budget_usd']:
                raise SystemExit(f'budget ${ok["budget_usd"]} reached; nothing new started')
            c, r, lean = todo.pop(0)
            tries[c] = tries.get(c, 0) + 1
            out = part_dir(a.model, c)
            extra = (['--provider', 'siliconflow', '--estimate-missing-cost', '3e-7,1.2e-6'] if a.model == 'qwen'
                     else ['--reasoning-effort', m['effort'], '--estimate-missing-cost', '2e-7,1e-6'])
            if out.exists():
                size = lambda d: sum(f.stat().st_size for f in (d / 'case_caches').glob('*.json'))
                prev = sorted((d for d in out.parent.glob(out.name + '*') if (d / 'classifier_inputs.json').exists()),
                              key=lambda d: (size(d), d.stat().st_mtime))
                extra += ['--reuse-cache-from', str(prev[-1] if prev else out)]
                out = out.with_name(f'{out.name}_retry{time.strftime("%H%M%S")}')
            argv = N.argv(r, 'b0', a.model, [c]) + ['--condition', 'B2', '--condition-evidence', str(lean)]
            runner = 'run_open_model' if a.model == 'qwen' else 'run_long_output'
            with open(logs / f'{part_dir(a.model, c).name}.log', 'a') as log:
                running[c] = subprocess.Popen([PY, '-B', '-W', 'ignore', '-m', f'error_classification.ESEC.multi_turn.{runner}', *argv,
                                               *extra, '--output', str(out), '--execute'],
                                              cwd=ROOT, stdout=log, stderr=log, env=dict(os.environ, PYTHONPATH=str(ROOT)))
        time.sleep(10)
    print('DONE, spent', round(spent(), 4), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('run', 'status'))
    ap.add_argument('--model', choices=N.MODELS, default='luna')
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    else:
        rd = ready(a.model)
        done = sum(1 for c in rd if any(d.is_dir() and N.done(d, [c]) for d in part_dir(a.model, c).parent.glob(part_dir(a.model, c).name + '*')))
        print(a.model, 'QG ready', len(rd), 'B2 done', done)


if __name__ == '__main__':
    main()
