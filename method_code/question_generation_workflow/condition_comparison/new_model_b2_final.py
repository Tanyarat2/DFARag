"""B2 final for the new-model runs (free: finalize --reuse with the B0 final's E9/E12 records, then score).

Sources: one parts_b2 folder per turn (work/<model>/parts_b2). A turn whose QG never finished (no B2
packet) is classified like B0 (same rule as a turn with no usable probe): its B0 final prediction is used,
recorded in README.json as `no_b2_packet_turns`.
Output: result/error_classification_new/b2/multi_turn/<model>/ (same names as b0/b1).
"""
import json, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_model_mtrag as N          # noqa: E402
import new_model_b2 as B             # noqa: E402
from compare_raptor_n_conditions import V  # noqa: E402

model = sys.argv[1]
pub = N.OUT / 'b2' / 'multi_turn' / model
names = {'error_classification_{r}_N.json': 'predictions_final.json', 'comparison_{r}_N.json': 'comparison_final.json',
         'metric/{r}_N.json': 'score_final.json'}
for r in N.RAGS:
    dst = pub / 'runs' / f'{r.lower()}_n_b2_final'
    if not dst.exists():
        b0 = N.OUT / 'b0' / 'multi_turn' / model / 'runs' / f'{r.lower()}_n_b0_final'
        b0pred = json.loads((b0 / 'predictions_by_query.json').read_text())
        runs, missing = [], []
        for c in N.ids(r):
            d = B.part_dir(model, c)
            # first try, else the newest '_retry*' folder that has this turn (fixed 2026-12-23: before, a
            # turn whose first try failed fell back to B0 even when a retry had finished)
            tries = [d] + sorted(d.parent.glob(d.name + '_retry*'), reverse=True)
            hit = next((x for x in tries if (x / 'predictions_by_query.json').exists()
                        and c in json.loads((x / 'predictions_by_query.json').read_text())), None)
            if hit:
                runs.append(hit.resolve())
            else:
                missing.append(c)
        with tempfile.TemporaryDirectory(dir=N.WORK) as t:
            t = Path(t).resolve()
            if missing:
                m = t / 'no_b2_packet_as_b0'
                m.mkdir()
                (m / 'predictions_by_query.json').write_text(json.dumps({c: b0pred[c] for c in missing}, indent=2, ensure_ascii=False))
                runs.append(m)
            checks = t / 'final_checks.json'
            shutil.copy(b0 / 'final_checks.json', checks)
            V.build(f'MESEC B2 (v10 questions by {model}), {N.MODELS[model]["id"]}, same E9/E12 records as B0',
                    runs, dst.resolve(), checks, N.data(r).resolve(), N.labels(r).resolve())
        rd = json.loads((dst / 'README.json').read_text())
        rd['sources'] = [s for s in rd['sources'] if 'no_b2_packet_as_b0' not in s]
        rd['no_b2_packet_turns'] = missing
        (dst / 'README.json').write_text(json.dumps(rd, indent=2))
    (pub / 'metric').mkdir(parents=True, exist_ok=True)
    for to, frm in names.items():
        f = pub / to.format(r=r)
        if not f.exists():
            shutil.copy(dst / frm, f)
    print(model, r, json.loads((dst / 'score_final.json').read_text()).get('micro'))
