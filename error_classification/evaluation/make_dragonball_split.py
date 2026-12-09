"""Split the Dragon Ball single-turn cases into development / practice / held-out (written once, then fixed).

  development  the 10 cases already used to build and tune our method (first-10 comparison runs)
  practice     40 cases we may look at and fix the method on
  held_out     the rest; scored once at the end with a frozen method version, no changes afterwards

Stratified by query_type (a property of the question, not a human error label), fixed seed.
No human error label (error_stage / error_category) is read here.

Run from the project root:  python3 -B -m error_classification.evaluation.make_dragonball_split
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'dataset/singleturn/annotations_with_passages_final_answer.jsonl'
OUTPUT = ROOT / 'dataset/singleturn/splits/dragonball_split_v1.json'
DEVELOPMENT = ['2159', '2160', '2167', '2182', '2192', '2195', '2207', '2218', '2248', '2249']
PRACTICE_SIZE = 40
SEED = 20261129


def make_split(rows):
    by_type = {}
    for r in rows:
        q = str(r['query_id'])
        if q not in DEVELOPMENT:
            by_type.setdefault(r['query_type'], []).append(q)
    rest = sum(len(v) for v in by_type.values())
    rng = random.Random(SEED)
    # largest-remainder allocation so practice has each question type in proportion
    quotas = {t: PRACTICE_SIZE * len(v) / rest for t, v in sorted(by_type.items())}
    take = {t: int(x) for t, x in quotas.items()}
    for t in sorted(quotas, key=lambda t: (-(quotas[t] - take[t]), t))[:PRACTICE_SIZE - sum(take.values())]:
        take[t] += 1
    practice = []
    for t in sorted(by_type):
        ids = sorted(by_type[t], key=int)
        practice += rng.sample(ids, take[t])
    practice = sorted(practice, key=int)
    held_out = sorted((q for v in by_type.values() for q in v if q not in practice), key=int)
    return practice, held_out, take


def main():
    if OUTPUT.exists():
        raise SystemExit(f'{OUTPUT} already exists; the split is fixed once written')
    rows = [json.loads(l) for l in (ROOT / SOURCE).read_text().splitlines() if l.strip()]
    practice, held_out, take = make_split(rows)
    qtype = {str(r['query_id']): r['query_type'] for r in rows}
    count = lambda ids: {t: sum(qtype[q] == t for q in ids) for t in sorted(set(qtype.values()))}
    split = dict(
        version='dragonball_split_v1', case_source=SOURCE, seed=SEED, stratified_by='query_type',
        human_labels_read=False,
        disclosure=('Before the split, aggregate human-label counts for the 20 "Irrelevant Unsolvable Question" '
                    'cases were seen during development (E9 x15, E4 x4, E8 x1), not which case has which label. '
                    'Those cases were split like all others.'),
        counts=dict(development=len(DEVELOPMENT), practice=len(practice), held_out=len(held_out)),
        query_types=dict(development=count(DEVELOPMENT), practice=count(practice), held_out=count(held_out)),
        development=DEVELOPMENT, practice=practice, held_out=held_out)
    assert len(set(DEVELOPMENT) | set(practice) | set(held_out)) == len(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(split, indent=2) + '\n')
    print(json.dumps(split['counts']), json.dumps(split['query_types'], indent=1))


if __name__ == '__main__':
    main()
