"""Dragon Ball B2 packets for the condition classifier from a B2-H run (free; no model calls, no network).

Per case: build_package (to_b2_package.py) -> outcome tags per question from the run log (found / not_found,
not_found_kind, action; as build_two_part.py did, without PART A) -> E6 fix of 2026-12-09 (compact_unsupported.py:
text of new passages from a search that found nothing is replaced by a note + a one-line outcome summary) ->
gold/label check -> U1 B2 schema + condition rules. PART A (Xie coverage of the same questions) is NOT built.

  /usr/bin/python3.12 -B question_generation_workflow/b2_hypothesis_probe/build_dragonball_packets.py --run <run> --output <new folder>
"""
import argparse, json, socket, sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'question_generation_workflow/b2_dynamic_method'), str(ROOT), str(HERE.parent)]
from b2_label_pair_probe.build_b2_packages import check_clean, SOURCE        # noqa: E402
from b2_label_pair_probe.to_b2_package import build_package                   # noqa: E402
from b2_hypothesis_probe.compact_unsupported import compact                   # noqa: E402
from integration.condition_evidence import FrozenBase, base_projection, b2_package   # noqa: E402
from error_classification.evidence_staged_method.data.case_io import build_case_input  # noqa: E402


def outcome_tags(pkg, decision):
    """Outcome per packet question = its round, kept by the converter's own rule (select_tests: first of each
    (normalized question, purpose), then at most MAX_QUESTIONS)."""
    from b2_label_pair_probe.to_b2_package import _norm, purpose_of, MAX_QUESTIONS
    from b2_hypothesis_probe.package import tests as b2h_tests
    rounds = decision.get('rounds') or []
    tests, _ = b2h_tests(decision)
    kept, seen = [], set()
    for r, t in zip(rounds, tests):
        key = (_norm(t['question']), purpose_of(t))
        if key not in seen:
            seen.add(key)
            kept.append(r)
    kept = kept[:MAX_QUESTIONS]
    if [r['question'] for r in kept] != [q['question'] for q in pkg['subquestions']]:
        raise SystemExit(f"{decision.get('case_id')}: package questions differ from the run log rounds")
    return {q['id']: dict(outcome=r['outcome'], not_found_kind=r.get('not_found_kind'), action=r['action'])
            for q, r in zip(pkg['subquestions'], kept)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source = {str(json.loads(l)['query_id']): json.loads(l) for l in SOURCE.read_text().splitlines() if l.strip()}
    a.output.mkdir(parents=True)
    rep = dict(run=str(a.run), script='build_dragonball_packets.py', cases={})
    with ExitStack() as st:
        st.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('network denied')))
        st.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('network denied')))
        for d in sorted(x for x in a.run.iterdir() if (x / 'decision.json').exists()):
            cid = d.name
            case = build_case_input(source[cid])
            dec = json.loads((d / 'decision.json').read_text())
            pkg = build_package(case, dec, d / 'calls.jsonl')
            if pkg['subquestions']:
                pkg['dynamic_diagnostic_state']['outcomes'] = outcome_tags(pkg, dec)
                pkg, n = compact(pkg)
            else:
                n = 0
            check_clean(pkg)
            FrozenBase.from_case(base_projection(case)).condition('B2', pkg)
            b2_package(pkg)
            (a.output / f'{cid}.json').write_text(json.dumps(pkg, ensure_ascii=False, indent=2) + '\n')
            rep['cases'][cid] = dict(questions=len(pkg['subquestions']), compacted=n)
    r = rep['cases'].values()
    rep['totals'] = dict(cases=len(r), with_questions=sum(x['questions'] > 0 for x in r),
                         questions=sum(x['questions'] for x in r), compacted=sum(x['compacted'] for x in r))
    (a.output / 'summary.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(rep['totals'])


if __name__ == '__main__':
    main()
