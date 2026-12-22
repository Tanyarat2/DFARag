"""Build small, schema-compatible mtRAG B2 packets from saved probe judgments.

Offline only. Reads raw packets and decision.json, never labels, reference data or
model clients. Keeps accepted excerpts instead of passage inventories/full answers.
Required MESEC identifiers stay; audit mappings live in the report, outside prompts.
--generator-only is a post-hoc evidence ablation, not a new generator-only QG run.
Existing packets, compact v2 and the classifier are unchanged.
"""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from error_classification.ESEC.multi_turn import conditions
sys.path.insert(0, str(ROOT / 'question_generation_workflow'))
from b2_hypothesis_probe.diagnostic_v7 import evidence_decision, hint_finding

FINDING_VERSION = 'v1'   # set by --finding v2
FINDING_V2_DIFFERENT = (
    'The two answers differ on this point. Two answers that differ show only that the generator answered '
    'inconsistently; this alone does not identify which answer is wrong. Any judgement about the original answer must '
    'rest on the original input the generator received (its passages and the verified earlier conversation).')


def finding_v2(r, verdict):
    """The saved finding (gen_probe.finding) with one change (2026-12-11, after Raptor_N run raptor_n_gen_r2): a
    CLAIM_SOURCING follow-up that differs from the original answer is described as an inconsistency between two
    answers, not as 'DIFFERENT information'. Quote checks show that text exists, not which answer is right. No label
    names, no instruction to add or remove a label. Every other finding is returned unchanged."""
    text = r['finding']
    if verdict.get('policy') == 'mtrag_gen_v5':
        return text   # v5 already renders neutral comparisons and separate exact spans
    if r['family'] == 'CLAIM_SOURCING' and verdict.get('original_relation') == 'different':
        old = f"Compared with the original answer (\"{verdict['original_quote']}\"): DIFFERENT information."
        if old not in text:
            raise ValueError('saved finding does not have the expected v1 sentence')
        text = text.replace(old, f"Compared with the original answer (\"{verdict['original_quote']}\"): "
                            + FINDING_V2_DIFFERENT)
    return text

POLICY = 'b2h_lean_mtrag_v1'
SCOPE = (
    'Later probes only; judge outcomes are advisory. not_found means no fully '
    'supported match was verified, including partly/rejected judgments; it does '
    'not mean the answer said nothing or information is absent. Search judgments '
    'cover only evaluated new passages, not all returned or original passages. '
    'Generator probes reused original selected passages with history none. '
    'Only accepted excerpts are shown; omitted arrays are not empty RAG inputs. '
    'Quote checks establish text presence, not factual correctness or entailment.'
)


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.lower().replace('’', "'")))


SCOPE_GEN = (
    'Later probes only; findings are advisory. Every probe went to the answer generator with the same 5 passages it '
    'originally received (no new retrieval): without the earlier conversation, or, for a pair, also inside the '
    'original conversation. Quote checks establish text presence, not factual correctness or entailment. Statements '
    'that the passages do not state something, or that the original answer does not respond to a need, are the '
    "judge's reading and were not quote-checked."
)

SCOPE_REVIEW = (
    'No follow-up question was asked to the RAG for this turn. The only finding is a review of the original answer: '
    'the user message could be read in more than one way, and a judge noted which reading the original answer '
    'responds to. Supporting quotes are checked for text presence; the judge\'s reading is advisory.'
)


def gen_result(r, obs, way_question, probe_type=None):
    """mtrag_gen round (gen_probe.py) -> (outcome record, answer excerpt or None, trace). way_question: the probe's
    question, which tells which answer of a pair this probe is; when both halves have the SAME text (mtrag_gen_v2
    need check) the probe's type tells it (reference_history = inside the original conversation)."""
    if r['outcome'] not in ('found', 'not_found', 'unknown'):   # unknown (mtrag_gen_v4): kept, never read as not_found
        raise ValueError('error outcome; do not turn an error into negative evidence')
    v = r['verdicts'][0]
    way = 'in_conversation' if r.get('question_in_conversation') and way_question == r['question_in_conversation'] \
        else 'without_conversation'
    if r.get('question_in_conversation') and r['question_in_conversation'] == r['question']:
        if probe_type not in ('reference_history', 'answer_coverage', 'reference_explicit'):
            raise ValueError('same-text pair: probe type needed to tell the two halves apart')
        way = 'in_conversation' if probe_type == 'reference_history' else 'without_conversation'
    mine = next((a for a in v['answers'] if a['way'] == way), None)
    if mine is None:
        raise ValueError('pair answer missing')
    quote = excerpt(mine['text_quote'], obs.get('answer') or '') if mine['text_quote'] else None
    result = dict(action='generator_history' if way == 'in_conversation' else 'generator_top5', family=r['family'],
                  target=r.get('target', ''), outcome=r['outcome'], way=way)
    if v.get('policy') == 'mtrag_gen_v5':
        result['answer_quotes'] = [excerpt(q, obs.get('answer') or '') for q in mine.get('text_quotes', [])]
        result['evidence_policy'] = v['policy']
    if way == 'without_conversation':
        result['finding'] = finding_v2(r, v) if FINDING_VERSION == 'v2' else r['finding']   # v2 need check: saved text
    else:
        result['finding'] = 'Second half of a pair; the finding is given with the first half.'
    trace = dict(retrieved_candidates='not run: original selected passages reused',
                 generation_context='same original selected passages; ' +
                 ('original earlier conversation' if way == 'in_conversation' else 'history none'))
    return result, quote, trace


def excerpt(quote, text):
    """Reject an accepted record whose excerpt is absent from its saved text."""
    needle = normalized(quote)
    if not needle or needle not in normalized(text):
        raise ValueError('accepted excerpt is absent from saved probe text')
    return quote


def review_findings(decision):
    """mtrag_gen_v4: the readings check of an ambiguous / insufficient-context need, as a review finding (no RAG
    call, no label). Empty for every other profile."""
    chk = (decision or {}).get('need_check', {}).get('readings_check')
    if not chk:
        return []
    return [dict(kind='need_readings', finding=chk['finding'],
                 readings=[dict(reading=r['reading'], support_quote=r['support_quote'], responds=r['responds'])
                           for r in chk['readings']],
                 original_quote=chk['original_quote'], quote_verified=chk['quote_verified'],
                 **({'original_quotes': chk['original_quotes']} if 'original_quotes' in chk else {}))]


def build_packet(packet, rounds, generator_only=False, findings=(), evidence='all'):
    """Return (packet or None, audit). Source inputs are never modified. findings: review findings (v4); a turn
    with findings but no probe still gets a packet. evidence 'v7': diagnostic_v7.evidence_decision picks which unknown
    rounds are sent; the others appear in the audit with the reason."""
    questions, observations, outcomes, audit = [], [], {}, []
    gen_rounds = False
    for question, obs in zip(packet['subquestions'], packet['probe_observations']):
        r = rounds[obs['question']]
        action, outcome = r['action'], r['outcome']
        if 'finding' in r:   # mtrag_gen round
            if obs['execution_status'] != 'completed':
                raise ValueError('incomplete probe; do not turn an error into negative evidence')
            choice = evidence_decision(r) if evidence == 'v7' and outcome in ('found', 'not_found', 'unknown') else None
            if choice and not choice['send']:
                audit.append(dict(id=None, original_id=obs['subquestion_id'], question=obs['question'],
                                  evidence=choice))
                continue
            turn, sid = len(questions) + 1, f'd{len(questions) + 1}'
            q = {k: deepcopy(question[k]) for k in ('question', 'type', 'question_id')}
            q.update(id=sid, diagnostic_turn=turn)
            result, answer, trace = gen_result(r, obs, obs['question'], question.get('type'))
            gen_rounds = True
            if choice and choice['kind'] != 'as_judged':
                result['evidence_kind'] = choice['kind']
                if choice['kind'] == 'recheck_hint':
                    result['finding'] = hint_finding(r)
            body = dict(probe_id=sid, subquestion_id=sid, question_id=q['question_id'],
                        diagnostic_turn=turn, question=q['question'], question_type=q['type'],
                        answer=answer, retrieved_candidates=None, generation_context=[],
                        selected_documents_unverified=None, execution_status='completed',
                        trace_status=trace, answer_epistemic_status='unverified_generated_assertion')
            body['provenance'] = dict(source='new_diagnostic_execution',
                                      observation_sha256=conditions.digest(body),
                                      diagnostic_turn_id=obs['provenance']['diagnostic_turn_id'],
                                      sequence=turn, original_evidence_replaced=False)
            questions.append(q)
            observations.append(body)
            outcomes[sid] = result
            audit.append(dict(id=sid, original_id=obs['subquestion_id'], original_diagnostic_turn=obs['diagnostic_turn'],
                              source_observation_sha256=obs['provenance']['observation_sha256'],
                              **({'evidence': choice} if choice and outcome == 'unknown' else {})))
            continue
        if action not in ('search', 'generator_top5', 'generator_history') or outcome not in ('found', 'not_found'):
            raise ValueError('unknown action/outcome; do not turn an error into negative evidence')
        if generator_only and action == 'search':
            continue
        if obs['execution_status'] != 'completed':
            raise ValueError('incomplete probe; do not turn an error into negative evidence')
        turn, sid = len(questions) + 1, f'd{len(questions) + 1}'
        q = {k: deepcopy(question[k]) for k in ('question', 'type', 'question_id')}
        q.update(id=sid, diagnostic_turn=turn)
        accepted = [v for v in r.get('verdicts', []) if v.get('accepted')]
        if bool(accepted) != (outcome == 'found'):
            raise ValueError('saved outcome disagrees with accepted judgments')
        result = dict(action=action, target=r.get('target', ''), outcome=outcome,
                      judge_verdicts=dict(Counter(v.get('verdict', 'missing_verdict')
                                                 for v in r.get('verdicts', []))))
        answer, retrieved, context = None, None, None
        if action == 'search':
            candidates = {c['chunk_id']: c for c in obs.get('retrieved_candidates') or []}
            evaluated = {c['chunk_id']: c['text'] for c in r['observation']['new_passages']}
            judged = {v['chunk_id'] for v in r.get('verdicts', [])}
            if not judged <= evaluated.keys():
                raise ValueError('search judgment refers to an unevaluated passage')
            result['scope'] = dict(returned=len(r['observation']['retrieved']),
                                   evaluated_new_passages=len(judged))
            if r.get('not_found_kind'):
                result['not_found_kind'] = r['not_found_kind']
            retrieved = []
            for v in accepted:
                pid = v['chunk_id']
                retrieved.append(dict(chunk_id=pid, retrieval_rank=candidates[pid]['retrieval_rank'],
                                      text=excerpt(v['text_quote'], evaluated[pid])))
            trace = dict(retrieved_candidates='accepted excerpts only; other results omitted',
                         generation_context='not run: search only')
        else:
            answer_quotes, supports = [], []
            original_ids = {c['chunk_id'] for c in obs.get('generation_context') or []}
            for v in accepted:
                quote = excerpt(v['text_quote'], obs.get('answer') or '')
                if quote not in answer_quotes:
                    answer_quotes.append(quote)
                ids = [c for c in re.split(r'[\s,;\[\]]+', v.get('passage_chunk_id', '')) if c]
                if not ids or not set(ids) <= original_ids or not v.get('passage_quote'):
                    raise ValueError('accepted generator judgment lacks original passage support')
                supports.append(dict(chunk_ids=ids, quote=v['passage_quote']))
            answer = ' [...] '.join(answer_quotes) if answer_quotes else None
            context = []
            if supports:
                result['supporting_passages'] = supports
            trace = dict(retrieved_candidates='not run: original selected passages reused',
                         generation_context='same original selected passages; excerpts in outcomes; ' +
                         ('original earlier conversation' if action == 'generator_history' else 'history none'))
        body = dict(probe_id=sid, subquestion_id=sid, question_id=q['question_id'],
                    diagnostic_turn=turn, question=q['question'], question_type=q['type'],
                    answer=answer, retrieved_candidates=retrieved, generation_context=context,
                    selected_documents_unverified=None, execution_status='completed',
                    trace_status=trace, answer_epistemic_status='unverified_generated_assertion')
        # This hash describes this projection, not the unabridged source observation.
        body['provenance'] = dict(source='new_diagnostic_execution',
                                  observation_sha256=conditions.digest(body),
                                  diagnostic_turn_id=obs['provenance']['diagnostic_turn_id'],
                                  sequence=turn, original_evidence_replaced=False)
        questions.append(q)
        observations.append(body)
        outcomes[sid] = result
        audit.append(dict(id=sid, original_id=obs['subquestion_id'],
                          original_diagnostic_turn=obs['diagnostic_turn'],
                          source_observation_sha256=obs['provenance']['observation_sha256']))
    if not questions and not findings:
        return None, audit
    scope = SCOPE_REVIEW if not questions else SCOPE_GEN if gen_rounds else SCOPE if all(o['action'] != 'generator_history' for o in outcomes.values()) else SCOPE.replace(
        'with history none.', 'with history none (generator_top5) or with the original earlier conversation '
        '(generator_history).')
    state = dict(hypotheses={}, unknowns=[], unresolved_target_ids=[], outcomes=outcomes,
                 policy=POLICY, scope=scope,
                 stopping=dict(status='posthoc_projection', rerun=False))
    if generator_only:
        state['selection'] = ('Post-hoc generator evidence filter; retained questions may have been '
                              'selected after earlier search results. This is not a generator-only QG rerun.')
    result = dict(subquestions=questions, probe_observations=observations,
                  dynamic_diagnostic_state=state)
    if findings:
        result['diagnostic_review_findings'] = list(findings)
    conditions.check_packet(result, 'B2')
    return result, audit


def convert(packets, run, generator_only=False, evidence='all'):
    out, audit, empty, unknown_rounds = {}, {}, [], {}
    empty_packet = dict(subquestions=[], probe_observations=[], dynamic_diagnostic_state=dict(
        hypotheses={}, unknowns=[], stopping={}, unresolved_target_ids=[]))
    extra = {d.parent.name for d in run.glob('*/decision.json')
             if review_findings(json.loads(d.read_text()))} - set(packets)   # v4: review finding only, no probe
    for cid in sorted(set(packets) | extra):
        packet = packets.get(cid, empty_packet)
        if cid in packets:
            conditions.check_packet(packet, 'B2')
        decisions = json.loads((run / cid / 'decision.json').read_text())
        rounds = {r['question']: r for r in decisions['rounds']}
        n = len(rounds)
        rounds.update({r['question_in_conversation']: r for r in decisions['rounds'] if r.get('question_in_conversation')})
        if n != len(decisions['rounds']) or len(rounds) != n + sum(
                bool(r.get('question_in_conversation')) and r['question_in_conversation'] != r['question']
                for r in decisions['rounds']):
            raise ValueError('duplicate saved probe question; cannot match unambiguously')
        result, mapping = build_packet(packet, rounds, generator_only, review_findings(decisions), evidence)
        if evidence == 'v7':
            for m in mapping:
                if 'evidence' in m:
                    unknown_rounds.setdefault((cid, m['question'] if m['id'] is None else result['subquestions'][
                        int(m['id'][1:]) - 1]['question']), m['evidence'])
        if result is None:
            empty.append(cid)
        else:
            out[cid], audit[cid] = result, mapping
    # size check only (report): render as a B2 turn; since 2026-12-19 the default evidence heading names the condition
    before, conditions.STATE['condition'] = conditions.STATE['condition'], 'B2'
    try:
        rendered = [len(conditions.render('staged_retrieval_v1', '', p)) for p in out.values()]
    finally:
        conditions.STATE['condition'] = before
    report = dict(policy=POLICY, generator_only=generator_only, source_packets=len(packets),
                  review_finding_only_turns=sorted(extra),
                  packets=len(out), probes=sum(len(p['subquestions']) for p in out.values()),
                  source_turns_without_retained_probes=empty,
                  packet_chars_before=sum(len(json.dumps(p, ensure_ascii=False)) for p in packets.values()),
                  packet_chars_after=sum(len(json.dumps(p, ensure_ascii=False)) for p in out.values()),
                  rendered_block_chars=dict(total=sum(rendered),
                                            mean=round(sum(rendered) / len(rendered), 1) if rendered else 0,
                                            max=max(rendered, default=0)),
                  audit=audit,
                  caveat='Post-hoc evidence ablation; no new QG or classifier run.' if generator_only
                         else 'Representation changed; no new QG or classifier run.')
    if evidence == 'v7':
        report['evidence_filter'] = dict(
            unit='probe group (a pair counts once)',
            unknown=len(unknown_rounds), sent=sum(e['send'] for e in unknown_rounds.values()),
            kinds=dict(Counter(e['kind'] for e in unknown_rounds.values())),
            not_sent_reasons=dict(Counter(e['reason'] for e in unknown_rounds.values() if not e['send'])),
            rounds=[dict(case_id=c, question=q, **e) for (c, q), e in unknown_rounds.items()])
    return out, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packets', type=Path, required=True, help='original raw b2_packets.json')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generator-only', action='store_true')
    parser.add_argument('--finding', choices=('v1', 'v2'), default='v1',
                        help='v2: a CLAIM follow-up that differs from the original is described as an inconsistency '
                             'between two answers (finding_v2 here); v1 = the finding saved by the QG run')
    parser.add_argument('--evidence', choices=('all', 'v7'), default='all',
                        help='v7: send an unknown round only when one of its judgments is usable '
                             '(diagnostic_v7.evidence_decision); all = every round, as before')
    parser.add_argument('--preview-case', help='unique case id or substring')
    parser.add_argument('--preview-output', type=Path)
    args = parser.parse_args(argv)
    global FINDING_VERSION
    FINDING_VERSION = args.finding
    if bool(args.preview_case) != bool(args.preview_output):
        parser.error('--preview-case and --preview-output must be supplied together')
    report_path = args.output.with_name(args.output.stem + '_report.json')
    paths = [args.output, report_path] + ([args.preview_output] if args.preview_output else [])
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error('output paths must be distinct and new; never overwrite a saved artifact')
    packets, report = convert(json.loads(args.packets.read_text()), args.run, args.generator_only, args.evidence)
    report.update(evidence_version=args.evidence, source=str(args.packets), run=str(args.run), finding_version=args.finding,
                  source_sha256=sha256(args.packets.read_bytes()).hexdigest())
    contents = [json.dumps(packets, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + '\n']
    if args.preview_case:
        matches = [cid for cid in packets if args.preview_case in cid]
        if len(matches) != 1:
            parser.error('preview case must match exactly one retained packet')
        contents.append(conditions.render('staged_retrieval_v1', '', packets[matches[0]]))
    for path, content in zip(paths, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
    print(json.dumps({k: v for k, v in report.items() if k not in ('audit', 'evidence_filter')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
