"""Score a MESEC run against the 2-of-3 human labels (mtRAG). Offline, no model calls.

Rules (dataset/evaluation_split/EVALUATION_RULES.md): score E4-E16 only (13 labels; E1-E3 not assessable),
micro P/R/F1, macro F1 over the same 13 labels, per-label P/R/F1, exact match. Also: mean Jaccard per turn,
macro F1 over labels seen (human or predicted), and how many labels MESEC left undecided.
Predicted labels: predictions_by_query.json -> final_detection.failures.
Human labels: dataset/final_annotate_result/final_annotation_<RAG>.json -> final_labels (status 'failure' or 'no_failure').

  python -m error_classification.ESEC.multi_turn.score --run result/error_classification/ESEC_mtrag_raptor25 \
      --labels dataset/final_annotate_result/final_annotation_Raptor.json
Writes score.json and comparison.json into the run folder (refuses to overwrite).
"""
import argparse
import json
from pathlib import Path

SCORED = [f'E{i}' for i in range(4, 17)]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--predictions', default='predictions_by_query.json', help='file name inside --run')
    ap.add_argument('--tag', default='', help='suffix for output names, e.g. _final')
    a = ap.parse_args(argv)
    outs = [a.run / f'score{a.tag}.json', a.run / f'comparison{a.tag}.json']
    if any(p.exists() for p in outs):
        ap.error('refusing to overwrite score.json / comparison.json')
    preds = json.loads((a.run / a.predictions).read_text())
    human = {f"{c['id']}#{c['turn']}": c for c in json.loads(a.labels.read_text())['cases']}

    rows, missing = [], []
    for case_id, pred in preds.items():
        key = case_id.split(':', 1)[1]
        h = human.get(key)
        if h is None or h['status'] not in ('failure', 'no_failure'):
            missing.append(case_id)
            continue
        fd = pred.get('final_detection') or {}
        predicted = sorted(set(fd.get('failures') or []), key=lambda x: int(x[1:]))
        unresolved = sorted({u if isinstance(u, str) else u.get('code') for u in pred.get('unresolved_failures') or []} - {None})
        rows.append(dict(case_id=case_id, conversation_number=h['conversation_number'], turn=h['turn'],
                         human=h['final_labels'], predicted=predicted, unresolved=unresolved,
                         annotators=h['annotators'], votes=h['votes'],
                         technical_errors=sorted((fd.get('technical_errors') or {}).keys())))

    counts = {l: dict(tp=0, fp=0, fn=0, human=0, predicted=0) for l in SCORED}
    exact, jac = 0, []
    for r in rows:
        H = {l for l in r['human'] if l in SCORED}
        P = {l for l in r['predicted'] if l in SCORED}
        r['correct'] = sorted(H & P, key=lambda x: int(x[1:]))
        r['missed'] = sorted(H - P, key=lambda x: int(x[1:]))
        r['extra'] = sorted(P - H, key=lambda x: int(x[1:]))
        exact += H == P
        jac.append(len(H & P) / len(H | P) if H | P else 1.0)
        for l in SCORED:
            c = counts[l]
            c['tp'] += l in H and l in P
            c['fp'] += l in P and l not in H
            c['fn'] += l in H and l not in P
            c['human'] += l in H
            c['predicted'] += l in P
    per_label = {}
    for l, c in counts.items():
        p, rec, f = prf(c['tp'], c['fp'], c['fn'])
        per_label[l] = dict(c, precision=round(p, 3), recall=round(rec, 3), f1=round(f, 3))
    tp, fp, fn = (sum(c[k] for c in counts.values()) for k in ('tp', 'fp', 'fn'))
    mp, mr, mf = prf(tp, fp, fn)
    seen = [l for l in SCORED if counts[l]['human'] or counts[l]['predicted']]
    n = len(rows)
    score = dict(
        run=str(a.run), predictions=a.predictions, labels=str(a.labels), turns_scored=n, turns_skipped=missing,
        scored_labels=SCORED,
        micro=dict(precision=round(mp, 3), recall=round(mr, 3), f1=round(mf, 3), tp=tp, fp=fp, fn=fn),
        macro_f1_13=round(sum(per_label[l]['f1'] for l in SCORED) / len(SCORED), 3),
        macro_f1_seen=round(sum(per_label[l]['f1'] for l in seen) / len(seen), 3) if seen else None,
        exact_match=round(exact / n, 3) if n else None, exact_match_count=exact,
        mean_jaccard=round(sum(jac) / n, 3) if n else None,
        turns_with_unresolved=sum(bool(r['unresolved']) for r in rows),
        turns_with_technical_errors=sum(bool(r['technical_errors']) for r in rows),
        per_label=per_label)
    outs[0].write_text(json.dumps(score, indent=2))
    outs[1].write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(json.dumps({k: score[k] for k in ('turns_scored', 'micro', 'macro_f1_13', 'macro_f1_seen', 'exact_match',
                                             'mean_jaccard', 'turns_with_unresolved', 'turns_with_technical_errors')}))


if __name__ == '__main__':
    main()
