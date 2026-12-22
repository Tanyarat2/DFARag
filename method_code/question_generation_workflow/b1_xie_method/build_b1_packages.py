"""Convert a saved Xie (B1) coverage file into U1 B1 packets: one <query_id>.json per case with
`subquestions` + `xie_coverage` (the only fields U1 allows for B1; see
question_generation_workflow/b2_dynamic_method/integration/condition_evidence.py).

The packet layout is the same as b1_packet() in
question_generation_workflow/b2_dynamic_method/development/dragonball_b2_small3_20261127/prepare_inputs.py.

Checks per case (reported in manifest.json; a failed check stops the build):
  - the question equals the dataset question;
  - the B1 rag_answer equals the dataset rag_answer_final (the answer being classified);
  - no gold or label field is copied (only the whitelisted coverage keys are kept).

Usage (free, no model calls):
  /usr/bin/python3.12 -B question_generation_workflow/b1_xie_method/build_b1_packages.py \
      --coverage result/question_generation/b1/single_turn/dragonball_all235/coverage_results.jsonl \
      --output question_generation_workflow/b1_xie_method/b1_packages/dragonball_all235
B1-core6 ablation: add --keep-core 6 (core subquestions first).
Refuses to overwrite --output.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'dataset/singleturn/annotations_with_passages_final_answer.jsonl'
COVERAGE_KEYS = ('sub_questions_with_types', 'answer_judgments', 'answer_coverage', 'answer_coverage_status',
                 'retrieved_coverage', 'retrieved_coverage_status', 'coverage_by_doc', 'coverage_errors')
FORBIDDEN = ('answer', 'gold_documents', 'indexed_reference_chunks', 'gold_supporting_excerpt_matches',
             'gold_document_provenance', 'error_stage', 'error_category', 'gold', 'gold_answers', 'labels')


def keep_core(row, n):
    """B1-coreN ablation: keep n subquestions, core first (Xie order), filling with the others in order;
    the kept ones stay in their original order. Coverage results are filtered to the kept questions."""
    items = row['sub_questions_with_types']
    core = [i for i, s in enumerate(items) if s['type'] == 'core']
    rest = [i for i, s in enumerate(items) if s['type'] != 'core']
    keep = sorted((core + rest)[:n])
    kept = [items[i] for i in keep]
    qs = {s['sub_question'] for s in kept}
    out = dict(row, sub_questions_with_types=kept)
    out['answer_judgments'] = [j for j in row.get('answer_judgments') or [] if j.get('question') in qs]
    for k in ('answer_coverage', 'answer_coverage_status', 'retrieved_coverage', 'retrieved_coverage_status'):
        out[k] = {q: v for q, v in (row.get(k) or {}).items() if q in qs}
    out['coverage_by_doc'] = {d: dict(v, judgments=[j for j in v.get('judgments') or [] if j.get('question') in qs])
                              for d, v in (row.get('coverage_by_doc') or {}).items()}
    return out


def packet(row):
    return dict(
        subquestions=[dict(id=f's{i}', question=s['sub_question'], type=s['type'])
                      for i, s in enumerate(row['sub_questions_with_types'], 1)],
        xie_coverage={k: row[k] for k in COVERAGE_KEYS if k in row})


def checks(row, case):
    return dict(question_matches=row['question'] == case['question'],
                b1_answer_is_rag_answer_final=row.get('rag_answer') == case['rag_answer_final'],
                coverage_errors=len(row.get('coverage_errors') or []))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--coverage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--keep-core', type=int, help='B1-coreN ablation: keep N subquestions, core first')
    p.add_argument('--cases', choices=('all', 'tuning'), default='all')
    args = p.parse_args()
    source = {str(json.loads(l)['query_id']): json.loads(l) for l in SOURCE.read_text().splitlines() if l.strip()}
    rows = [json.loads(l) for l in args.coverage.read_text().splitlines() if l.strip()]
    if args.cases == 'tuning':
        sp = json.loads((ROOT / 'dataset/singleturn/splits/dragonball_split_v1.json').read_text())
        tuning = {str(c) for c in sp['development'] + sp['practice']}
        rows = [r for r in rows if str(r['query_id']) in tuning]
    if args.keep_core:
        rows = [keep_core(r, args.keep_core) for r in rows]
    args.output.mkdir(parents=True)   # refuses to overwrite
    manifest = dict(coverage=str(args.coverage), keep_core=args.keep_core, cases_filter=args.cases, cases={})
    for row in rows:
        qid = str(row['query_id'])
        c = checks(row, source[qid])
        if not (c['question_matches'] and c['b1_answer_is_rag_answer_final']):
            raise SystemExit(f'{qid}: check failed {c}')
        pk = packet(row)
        text = json.dumps(pk, ensure_ascii=False, indent=2)
        bad = [k for k in FORBIDDEN if f'"{k}"' in text]
        if bad:
            raise SystemExit(f'{qid}: forbidden field in packet {bad}')
        (args.output / f'{qid}.json').write_text(text + '\n')
        manifest['cases'][qid] = dict(c, subquestions=len(pk['subquestions']),
                                      chars=len(json.dumps(pk, ensure_ascii=False, sort_keys=True)))
    n = [v['subquestions'] for v in manifest['cases'].values()]
    ch = sorted(v['chars'] for v in manifest['cases'].values())
    manifest['totals'] = dict(cases=len(n), subquestions=sum(n), avg_subquestions=round(sum(n) / len(n), 2),
                              cases_with_coverage_errors=[k for k, v in manifest['cases'].items() if v['coverage_errors']],
                              packet_chars_median=ch[len(ch) // 2], packet_chars_max=ch[-1])
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest['totals']))


if __name__ == '__main__':
    main()
