"""Turn mtRAG probe files (requests.jsonl + responses.jsonl, format mtrag_probe_v1) into B2 packets for MESEC.

  python question_generation_workflow/mtrag_probe_io/to_b2_packets.py \
      --requests <requests.jsonl> --responses <responses.jsonl> \
      --data Failure_data/Vector.jsonl [--data ...] [--method b2h] --output <packets.json>

Output: one JSON file {case_id: packet}, the shape `run.py --condition B2 --condition-evidence <file>` reads
(error_classification/ESEC/multi_turn/conditions.py). Every packet is checked there with B2_SCHEMA (max 6 questions)
and the gold/label key check before it is written. Offline: no model or RAG calls.

What goes in (all gold-free; only code facts, no judge):
  subquestions          the follow-up questions in probe_no order, each with a purpose type (see PURPOSE)
  probe_observations    what the RAG returned:
                          search                 retrieved candidates + the selected 5; no answer
                          generate_on_original   the original passages it was given + the answer
                          full_pipeline          retrieved + selected 5 (as generation context) + the answer
                        Passages that were already in the ORIGINAL retrieved list (and the original passages a
                        generate_on_original probe was given) keep only their id and a note: their text is in the
                        original case. Only NEW passages carry text. Off-topic text from
                        diagnostic searches was read as original-retrieval drift (E6) in the Dragon Ball runs.
  diagnostic_review_findings   per probe: new vs already-retrieved passage counts, history used, passages given
  dynamic_diagnostic_state     which probes each probe was based on (based_on), skipped error probes, stop info

What is read from Failure_data: only `case_id`, `retrieved_documents[].id` and `selected_passages[].id`.
Probes with status error are skipped (a technical error is not evidence) and counted in the state.
A turn with no usable probe gets no packet, so MESEC classifies it exactly like B0.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import validate as V  # noqa: E402

POLICY = 'mtrag_probe_to_b2_v1'
MAX_QUESTIONS = V.MAX_PER_CASE
# Purpose types (B2_SCHEMA PROBE_TYPES) when a request has no `purpose` field.
PURPOSE = {('search', 'none'): 'direct_retrieval',
           ('search', 'original'): 'reference_history',
           ('generate_on_original', 'none'): 'answer_coverage',
           ('generate_on_original', 'original'): 'answer_coverage',
           ('full_pipeline', 'none'): 'reference_explicit',
           ('full_pipeline', 'original'): 'reference_history'}
SEEN_NOTE = 'already in the original retrieved list (rank {}); text omitted, see the original case'
GIVEN_NOTE = 'original selected passage; text omitted, see the original case'


def _hex(*parts, n=32):
    return sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:n]


def read_data(paths):
    """case_id -> {'retrieved': {id: rank}, 'selected': {id: text}}; nothing else from the gold-carrying rows."""
    out = {}
    for path in paths:
        for line in Path(path).read_text(encoding='utf-8').split('\n'):
            if line.strip():
                row = json.loads(line)
                out[row['case_id']] = dict(
                    retrieved={str(d['id']): r for r, d in enumerate(row.get('retrieved_documents') or [], 1)},
                    selected={str(p['id']) for p in row.get('selected_passages') or []})
    return out


def purpose_of(req):
    return req.get('purpose') or PURPOSE[(req['mode'], req['history'])]


def passages(items, original, order_key):
    """Response passages -> schema items; text only for passages that are new to this turn."""
    out = []
    for i, p in enumerate(sorted(items or [], key=lambda p: p['rank']), 1):
        pid = str(p['id'])
        seen = original['retrieved'].get(pid)
        out.append({'chunk_id': pid, order_key: p['rank'] if order_key == 'retrieval_rank' else i,
                    'text': SEEN_NOTE.format(seen) if seen else p['text']})
    return out


def observation(req, resp, original):
    mode = req['mode']
    if mode == 'search':
        retrieved = passages(resp.get('retrieved'), original, 'retrieval_rank')
        return dict(answer=None, retrieved_candidates=retrieved, generation_context=None,
                    selected_documents_unverified=[dict(chunk_id=str(p['id']), rank=p['rank'])
                                                   for p in resp.get('selected') or []],
                    retrieval_query=resp.get('query_sent'), status='partial',
                    trace_status=dict(retrieved_candidates='recorded by the RAG runner; text kept for new passages only',
                                      generation_context='not_run: retrieval-only probe'))
    if mode == 'generate_on_original':
        context = [dict(chunk_id=pid, text=GIVEN_NOTE, ordinal=i)
                   for i, pid in enumerate(req['passage_ids'], 1)]
        return dict(answer=resp.get('answer'), retrieved_candidates=None, generation_context=context,
                    selected_documents_unverified=None, retrieval_query=None, status='observed',
                    trace_status=dict(retrieved_candidates='not_run: original selected passages reused',
                                      generation_context='original selected passages named in the request'))
    selected = passages(resp.get('selected'), original, 'ordinal')
    return dict(answer=resp.get('answer'), retrieved_candidates=passages(resp.get('retrieved'), original, 'retrieval_rank'),
                generation_context=selected, selected_documents_unverified=None,
                retrieval_query=resp.get('query_sent'), status='observed',
                trace_status=dict(retrieved_candidates='recorded by the RAG runner; text kept for new passages only',
                                  generation_context='the 5 passages this run selected (text kept for new passages only)'))


def finding(sid, req, resp, original):
    f = dict(subquestion_id=sid, mode=req['mode'], history=req['history'],
             reviewer='code facts from the RAG runner output (no model judgment)')
    if req['mode'] == 'generate_on_original':
        f['passages_given'] = list(req['passage_ids'])
    else:
        ids = [str(p['id']) for p in resp.get('retrieved') or []]
        sel = [str(p['id']) for p in resp.get('selected') or []]
        f.update(retrieved=len(ids), new_retrieved=sum(i not in original['retrieved'] for i in ids),
                 selected_new=[i for i in sel if i not in original['retrieved']],
                 selected_same_as_original=[i for i in sel if i in original['selected']])
    return f


def build_packet(case_id, pairs, original):
    """pairs: [(request, response)] of one turn; returns (packet or None, skipped request_ids)."""
    pairs = sorted(pairs, key=lambda p: p[0]['probe_no'])
    usable = [(q, r) for q, r in pairs if r['status'] == 'ok']
    skipped = [q['request_id'] for q, r in pairs if r['status'] != 'ok']
    if not usable:
        return None, skipped
    sids = {q['request_id']: f'diagnostic_{t}' for t, (q, _) in enumerate(usable, 1)}
    subquestions, observations, findings, based_on = [], [], [], {}
    for turn, (req, resp) in enumerate(usable, 1):
        sid, purpose = sids[req['request_id']], purpose_of(req)
        qid = _hex(case_id, req['question'], req['mode'], req['history'])
        subquestions.append(dict(id=sid, question=req['question'], type=purpose, question_id=qid, diagnostic_turn=turn))
        obs = observation(req, resp, original)
        if req['history'] == 'original':
            obs['trace_status']['generation_history'] = 'the original prior turns of this conversation (not repeated here)'
        body = dict(probe_id=f'probe_{turn}', subquestion_id=sid, question_id=qid, diagnostic_turn=turn,
                    question=req['question'], question_type=purpose, **obs, generation_history=[],
                    context_policy='fresh', execution_status='completed',
                    answer_epistemic_status='unverified_generated_assertion')
        body['provenance'] = dict(source='new_diagnostic_execution', observation_sha256=_hex(body, n=64),
                                  diagnostic_turn_id=_hex(case_id, sid, qid), sequence=turn,
                                  original_evidence_replaced=False)
        observations.append(body)
        findings.append(finding(sid, req, resp, original))
        based_on[sid] = [sids[b] for b in req.get('based_on') or [] if b in sids]
    state = dict(hypotheses={}, unknowns=[], unresolved_target_ids=[], based_on=based_on,
                 skipped_error_probes=len(skipped), policy=POLICY,
                 stopping=dict(status='budget_reached' if len(pairs) >= MAX_QUESTIONS else 'method_stopped',
                               reason=f'{len(usable)} usable probe(s), limit {MAX_QUESTIONS}'))
    return dict(subquestions=subquestions, probe_observations=observations,
                dynamic_diagnostic_state=state, diagnostic_review_findings=findings), skipped


def convert(requests_path, responses_path, data_paths, method=None):
    """Returns (packets {case_id: packet}, report). Raises ValueError when the files are not valid."""
    req_rows, e1 = V.read_jsonl(requests_path)
    resp_rows, e2 = V.read_jsonl(responses_path)
    data = {}
    for p in data_paths:
        data.update(V.load_data(p))
    errors = e1 + e2 + V.check_requests(req_rows, data) + V.check_responses(resp_rows, req_rows)
    if errors:
        raise ValueError('invalid probe files:\n' + '\n'.join(errors))
    requests = [r for _, r in req_rows if method is None or r['method'] == method]
    methods = {r['method'] for r in requests}
    by_case = {}
    for r in requests:
        by_case.setdefault(r['case_id'], set()).add(r['method'])
    mixed = sorted(c for c, m in by_case.items() if len(m) > 1)
    if mixed:
        raise ValueError(f'turns with probes from several methods (use --method): {mixed[:5]}')
    responses = {r['request_id']: r for _, r in resp_rows}
    originals = read_data(data_paths)
    grouped = {}
    for r in requests:
        grouped.setdefault(r['case_id'], []).append((r, responses[r['request_id']]))
    from error_classification.ESEC.multi_turn import conditions
    packets, skipped, empty = {}, {}, []
    for case_id, pairs in sorted(grouped.items()):
        packet, sk = build_packet(case_id, pairs, originals[case_id])
        if sk:
            skipped[case_id] = sk
        if packet is None:
            empty.append(case_id)
            continue
        conditions.check_packet(packet, 'B2')
        packets[case_id] = packet
    n = [len(p['subquestions']) for p in packets.values()]
    report = dict(policy=POLICY, methods=sorted(methods), turns_with_requests=len(grouped), packets=len(packets),
                  questions=sum(n), questions_per_packet=round(sum(n) / len(n), 2) if n else 0,
                  turns_without_usable_probe=empty, skipped_error_probes=skipped,
                  purposes={t: sum(q['type'] == t for p in packets.values() for q in p['subquestions'])
                            for t in sorted({q['type'] for p in packets.values() for q in p['subquestions']})})
    return packets, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--requests', type=Path, required=True)
    ap.add_argument('--responses', type=Path, required=True)
    ap.add_argument('--data', type=Path, action='append', required=True, help='Failure_data/<RAG>.jsonl (repeatable)')
    ap.add_argument('--method', help='keep only requests of this method')
    ap.add_argument('--output', type=Path, required=True, help='packets JSON file to create')
    a = ap.parse_args(argv)
    if a.output.exists():
        ap.error(f'{a.output} exists; choose a new file')
    try:
        packets, report = convert(a.requests, a.responses, a.data, a.method)
    except ValueError as e:
        print(e)
        return 1
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(packets, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    report_path = a.output.with_name(a.output.stem + '_report.json')
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'skipped_error_probes'}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
