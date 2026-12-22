"""Convert the saved mtRAG Xie (B1) coverage files into MESEC B1 packets: one JSON file {case_id: packet}.

Same packet as Dragon Ball (build_b1_packages.packet): `subquestions` + `xie_coverage`, nothing summarised or judged
again. Free: no model calls, no labels read.

Checks per turn (a failed check stops the build):
  - the turn exists in the dataset file, once, and every dataset turn has a B1 row;
  - rag_answer equals the dataset `answer` (the answer being classified);
  - `question` equals the user's message or the RAG's own `rewritten_query`; which one is recorded in the manifest.
    (The B1 subquestions were written from the rewrite. MESEC itself never sees the rewrite; the packet does not
    contain it, but subquestions derived from it are in the packet.)
  - coverage was judged on exactly the turn's selected passages, with no coverage errors;
  - subquestions are unique and have both coverage results;
  - the packet passes MESEC's own B1 check (allowed fields, no gold / label keys).

  .venvs/ragchecker-official/bin/python -B question_generation_workflow/b1_xie_method/build_b1_packages_mtrag.py \
      --rag Raptor --output question_generation_workflow/b1_xie_method/b1_packages/mtrag_raptor_n
--cases <json list or {rag: [ids]}> keeps only those turns. Writes b1_packets.json + manifest.json; never overwrites.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from error_classification.ESEC.multi_turn.conditions import check_packet
from question_generation_workflow.b1_xie_method.build_b1_packages import packet

RAGS = ('Raptor', 'HippoRag', 'Vector', 'SelfRAG')
COVERAGE = ROOT / 'result/question_generation/b1/multi_turn'
DATA = ROOT / 'dataset/Failure_data'


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').split('\n') if l.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(row, case):
    """(packet, info) for one turn; raises ValueError when a check fails."""
    cid = row['query_id']

    def need(ok, what):
        if not ok:
            raise ValueError(f'{cid}: {what}')
    need(case is not None and case['case_id'] == cid, 'not in the dataset file')
    need(row.get('rag_answer') == case['answer'], 'rag_answer differs from the classified answer')
    if row['question'] == case['question']:
        source = 'user_message'
    elif row['question'] == case.get('rewritten_query'):
        source = 'rag_rewritten_query'
    else:
        raise ValueError(f'{cid}: question is neither the user message nor the rewritten query')
    need(not row.get('coverage_errors'), 'coverage errors')
    judged = sorted(d['chunk_id'] for d in row['coverage_by_doc'].values())
    need(judged == sorted(p['id'] for p in case['selected_passages']), 'coverage used other passages')
    subs = [s['sub_question'] for s in row['sub_questions_with_types']]
    need(subs and len(subs) == len(set(subs)), 'missing or repeated subquestions')
    need(set(row['answer_coverage']) == set(subs) == set(row['retrieved_coverage']), 'coverage does not match subquestions')
    p = packet(row)
    check_packet(p, 'B1')
    return p, dict(question_source=source, subquestions=len(subs), chars=len(json.dumps(p, ensure_ascii=False)))


def build(rows, cases, only=None):
    by_id = {c['case_id']: c for c in cases}
    ids = [r['query_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('a turn appears twice in the coverage file')
    wanted = list(by_id) if only is None else list(only)
    if set(wanted) - set(ids):
        raise ValueError(f'no B1 row for {sorted(set(wanted) - set(ids))}')
    found = {r['query_id']: r for r in rows}
    out = {cid: convert(found[cid], by_id.get(cid)) for cid in wanted}
    return {c: p for c, (p, _) in out.items()}, {c: i for c, (_, i) in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rag', choices=RAGS, required=True)
    ap.add_argument('--coverage', type=Path)
    ap.add_argument('--model', choices=('luna', 'qwen'), default='luna', help='which B1 run: <RAG>_N/<model>/ (2026-12-16 layout)')
    ap.add_argument('--data', type=Path)
    ap.add_argument('--cases', type=Path, help='JSON list of case ids, or {rag: [ids]}')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args(argv)
    coverage = a.coverage or COVERAGE / f'{a.rag}_N/{a.model}/coverage_results.jsonl'
    data = a.data or DATA / f'{a.rag}.jsonl'
    only = json.loads(a.cases.read_text()) if a.cases else None
    if isinstance(only, dict):
        only = only[a.rag]
    packets, info = build(read_jsonl(coverage), read_jsonl(data), only)
    a.output.mkdir(parents=True)   # refuses to overwrite
    (a.output / 'b1_packets.json').write_text(json.dumps(packets, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    n, ch = [i['subquestions'] for i in info.values()], sorted(i['chars'] for i in info.values())
    totals = dict(turns=len(n), avg_subquestions=round(sum(n) / len(n), 2), packet_chars_median=ch[len(ch) // 2],
                  packet_chars_max=ch[-1],
                  from_rewritten_query=sum(i['question_source'] == 'rag_rewritten_query' for i in info.values()))
    (a.output / 'manifest.json').write_text(json.dumps(dict(
        rag=a.rag, coverage=str(coverage), coverage_sha256=sha(coverage), data=str(data), data_sha256=sha(data),
        totals=totals, turns=info), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(a.rag, json.dumps(totals))


if __name__ == '__main__':
    main()
