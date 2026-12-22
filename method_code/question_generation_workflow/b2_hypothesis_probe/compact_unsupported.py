"""E6 fix (2026-12-09): compact the unsupported new passages in two-part B2-H packages (free; no model calls).

Problem seen in U1 run tuning50_b2h_twopart_r1: when a follow-up SEARCH came back "not found" with new passages
that do not state the requested information (not_found_kind = new_passages_unsupported), PART B carried the full
text of those off-topic passages. The classifier read them as the original retrieval drifting to another topic and
moved the main label to E6 in 5 tuning cases (humans: E4 x4, E8 x1).

This script copies each package and, ONLY for search questions tagged new_passages_unsupported:
  - replaces the text of every retrieved candidate with OMITTED_TEXT (chunk_id, rank and doc_id are kept);
  - adds dynamic_diagnostic_state.outcomes[id].summary = a one-line, code-built statement of the outcome.
Everything else (questions, PART A, found outcomes, generator answers, review findings) is unchanged.
Nothing is re-judged; the outcome tag comes from the saved package. The input folder is only read; the output
folder must not exist.

  /usr/bin/python3.12 -B question_generation_workflow/b2_hypothesis_probe/compact_unsupported.py \
      --src question_generation_workflow/b2_hypothesis_probe/b2_packages/tuning50_b2h_v2_r2_twopart \
      --out question_generation_workflow/b2_hypothesis_probe/b2_packages/tuning50_b2h_v2_r2_twopart_e6fix
"""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'question_generation_workflow/b2_dynamic_method'), str(ROOT)]
from integration.condition_evidence import b2_package   # noqa: E402

OMITTED_TEXT = ('[text omitted: the judge found that this new passage does not state the requested information; '
                'it was returned for the diagnostic query, not for the original question]')


def summary(n, requested):
    what = f' "{requested}"' if requested else ' the requested information'
    return (f'A focused follow-up search for{what} returned {n} new passage(s) outside the original top 8; '
            'none of them states it. This search was a later diagnostic query, so the topic of its results says '
            'nothing about the original retrieval.')


def compact(pkg):
    pkg = deepcopy(pkg)
    outcomes = (pkg.get('dynamic_diagnostic_state') or {}).get('outcomes') or {}
    requested = {}
    for f in pkg.get('diagnostic_review_findings') or []:
        if f.get('subquestion_id') and f.get('requested_information'):
            requested.setdefault(f['subquestion_id'], f['requested_information'])
    changed = 0
    for probe in pkg.get('probe_observations') or []:
        tag = outcomes.get(probe['subquestion_id']) or {}
        if tag.get('action') != 'search' or tag.get('not_found_kind') != 'new_passages_unsupported':
            continue
        cands = probe.get('retrieved_candidates') or []
        for c in cands:
            c['text'] = OMITTED_TEXT
        tag['summary'] = summary(len(cands), requested.get(probe['subquestion_id']))
        changed += 1
    return pkg, changed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        sys.exit(f'refusing to overwrite {args.out}')
    files = sorted(f for f in args.src.glob('*.json') if f.stem.isdigit())
    out = {}
    for f in files:
        pkg, n = compact(json.loads(f.read_text()))
        b2_package(pkg)   # still a valid B2 package
        out[f.name] = (pkg, n)
    args.out.mkdir(parents=True)
    if (args.src / 'manifest.json').exists():   # copied unchanged, for provenance of the source build
        (args.out / 'source_manifest.json').write_bytes((args.src / 'manifest.json').read_bytes())
    for name, (pkg, _) in out.items():
        (args.out / name).write_text(json.dumps(pkg, ensure_ascii=False, indent=1))
    touched = {k[:-5]: n for k, (_, n) in out.items() if n}
    (args.out / '_compact_manifest.json').write_text(json.dumps(dict(
        source=str(args.src.relative_to(ROOT) if args.src.is_absolute() else args.src), script='compact_unsupported.py',
        cases=len(out), cases_changed=len(touched), questions_changed=touched), indent=1))
    print(f'{len(out)} packages, {len(touched)} changed, {sum(touched.values())} questions compacted: {touched}')


if __name__ == '__main__':
    main()
