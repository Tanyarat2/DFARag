"""Convert a pair-probe run (decision.json + calls.jsonl of one case) into the B0+B2 evidence package that the U1
adapter feeds to the classifier (question_generation_workflow/b2_dynamic_method/integration/condition_evidence.py, B2_SCHEMA).

What goes in (all gold-free; written 2026-12-04):
  subquestions                 the follow-up questions (at most 6, shared limit), each with a purpose type
  probe_observations           what the Dragon Ball RAG returned for each question:
                                 fresh search  -> retrieved_candidates (chunk text where it was recorded), no answer
                                 same top 5    -> generation_context = the original top 5, answer = the RAG's answer
  diagnostic_review_findings   the pair-probe judge's verdicts with verbatim quotes (code-checked)
  dynamic_diagnostic_state     which parts were probed and whether the judge found the requested information

What is NOT passed: the pair probe's own label (E4/E12/E13), ours_v2's labels, and anything from gold. The
classifier decides the label itself; question types describe purposes, never labels.

Purpose types (U1 PROBE_TYPES):
  E4 test  (focused fresh search for a part no top-8 passage states)        -> direct_retrieval
  E12 test (part stated in the top 5, answer left it out; re-asked on top 5) -> answer_coverage
  E13 test (answer contradicts a top-5 passage; re-asked on the same top 5)  -> evidence_verification

Selection: tests in pair-probe order, duplicate questions removed (the two plan runs often write the same question),
then at most MAX_DIAGNOSTIC_QUESTIONS (6, the team's shared limit in U1).
"""
from hashlib import sha256
import json
from pathlib import Path
import re

from integration.condition_evidence import MAX_DIAGNOSTIC_QUESTIONS as MAX_QUESTIONS   # shared limit (6)
PURPOSE = {'E4': 'direct_retrieval', 'E12': 'answer_coverage', 'E13': 'evidence_verification'}


def _hex(*parts, n=32):
    return sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:n]


def _norm(text):
    return re.sub(r'[^a-z0-9]+', ' ', (text or '').lower()).strip()


def judged_texts(decision, calls_path):
    """chunk_id -> text of the new passages the judge saw (decision.json keeps only their IDs)."""
    items = []
    for line in Path(calls_path).read_text().splitlines():
        row = json.loads(line)
        if row['stage'] == 'judge':
            request = row['request']
            user = request['messages'][1]['content'] if 'messages' in request else request['user']
            items = json.loads(user)['items']
    expected = []
    for test in decision.get('tests', []):
        if test['label'] == 'E4':
            expected += [c for c in test.get('new_passages', [])]
        else:
            expected.append(None)
    if len(expected) != len(items):
        raise ValueError(f'judge items ({len(items)}) do not match the recorded tests ({len(expected)})')
    return {c: item['text'] for c, item in zip(expected, items) if c is not None}


def v8_tests(decision):
    """v8 asks every part two ways; give each way the v7 test shape (the label here only picks the purpose type)."""
    tests, texts = [], {}
    for part in decision.get('tests', []):
        texts.update({p['chunk_id']: p['text'] for p in part['search']['new_passages']})
        common = dict(part=part['part'], question=part['question'], support_chunk_id=part.get('support_chunk_id', ''))
        tests.append(dict(common, label='E4', retrieved=part['search']['retrieved'],
                          new_passages=[p['chunk_id'] for p in part['search']['new_passages']],
                          verdicts=part['search']['verdicts'], opposite=part['opposite'].get('original_passages')))
        tests.append(dict(common, label='E13' if part.get('plan_conflict') else 'E12', answer=part['top5']['answer'],
                          verdicts=part['top5']['verdicts'], opposite=part['opposite'].get('original_answer')))
    return tests, texts


def purpose_of(test):
    return test.get('purpose') or PURPOSE[test['label']]


def is_search(test):
    return test.get('way', 'search' if test.get('label') == 'E4' else 'top5') == 'search'


def select_tests(decision):
    chosen, seen = [], set()
    for test in decision.get('tests', []):
        key = (_norm(test['question']), purpose_of(test))   # same question asked two ways counts twice
        if key in seen:
            continue
        seen.add(key)
        chosen.append(test)
    return chosen[:MAX_QUESTIONS]


def build_package(case, decision, calls_path):
    """case: the classifier case (build_case_input); decision/calls: the pair-probe output of that case."""
    if decision.get('version', '').find('goldfree') < 0:
        raise ValueError('only gold-free pair-probe versions (v5 and later) may become B2 evidence')
    top8 = {c['chunk_id']: c['text'] for c in case.get('retrieved_candidates') or []}
    top5 = [dict(chunk_id=c['chunk_id'], text=c['text'], ordinal=i)
            for i, c in enumerate(case.get('generation_context') or [], 1)]
    b2h = decision['version'].startswith('b2h')
    if b2h:   # the user's method, in its own folder question_generation_workflow/b2_hypothesis_probe/
        from b2_hypothesis_probe import package as b2h_package
        tests, found_texts = b2h_package.tests(decision)
        decision = dict(decision, tests=tests)
    elif decision['version'].startswith('pair_probe_v8'):
        tests, found_texts = v8_tests(decision)
        decision = dict(decision, tests=tests)
    else:
        found_texts = judged_texts(decision, calls_path)
    texts = dict(top8, **found_texts)
    subquestions, observations, findings, hypotheses = [], [], [], {}
    for turn, test in enumerate(select_tests(decision), 1):
        purpose = purpose_of(test)
        qid = _hex(case['case_id'], test['question'])
        sid = f'diagnostic_{turn}'
        subquestions.append(dict(id=sid, question=test['question'], type=purpose, question_id=qid, diagnostic_turn=turn))
        if is_search(test):
            retrieved = [dict(chunk_id=c, text=texts[c], retrieval_rank=r)
                         for r, c in enumerate(test.get('retrieved', []), 1) if c in texts]
            observation = dict(answer=None, retrieved_candidates=retrieved, generation_context=None,
                               retrieval_query=test['question'], status='partial',
                               trace_status=dict(retrieved_candidates=(
                                   'recorded' if len(retrieved) == len(test.get('retrieved', [])) else
                                   'partial: text kept only for original top-8 chunks and judged new chunks'),
                                   generation_context='not_run: retrieval-only probe'),
                               new_chunk_ids=[c for c in test.get('new_passages', [])])
        else:
            observation = dict(answer=test.get('answer'), retrieved_candidates=None, generation_context=top5,
                               retrieval_query=None, status='observed',
                               trace_status=dict(retrieved_candidates='not_run: original top 5 reused',
                                                 generation_context='verified: original generator top 5'),
                               new_chunk_ids=None)
        new_ids = observation.pop('new_chunk_ids')
        body = dict(probe_id=f'probe_{turn}', subquestion_id=sid, question_id=qid, diagnostic_turn=turn,
                    question=test['question'], question_type=purpose, **observation,
                    selected_documents_unverified=None, generation_history=[], context_policy='fresh',
                    execution_status='completed', answer_epistemic_status='unverified_generated_assertion')
        body['provenance'] = dict(source='new_diagnostic_execution', observation_sha256=_hex(body, n=64),
                                  diagnostic_turn_id=_hex(case['case_id'], sid, qid), sequence=turn,
                                  original_evidence_replaced=False)
        observations.append(body)
        found = any(v.get('accepted') for v in test.get('verdicts', []))
        hypotheses[sid] = 'requested_information_found' if found else 'requested_information_not_found'
        for v in test.get('verdicts', []):
            findings.append(dict(
                subquestion_id=sid, requested_information=test['part'],
                text_kind='new_passage' if v.get('chunk_id') else 'diagnostic_answer', chunk_id=v.get('chunk_id'),
                new_chunk=(v.get('chunk_id') in new_ids) if new_ids is not None else None,
                verdict=v.get('verdict'), quotes_verified=bool(v.get('accepted')),
                information=v.get('information', ''), text_quote=v.get('text_quote', ''),
                supporting_original_passage_quote=v.get('passage_quote', ''),
                reviewer='b2_label_pair_probe judge (gold-free; verdict and quotes are model output, quotes checked by code)'))
        if test.get('opposite'):
            o = test['opposite']
            findings.append(dict(
                subquestion_id=sid, requested_information=test['part'],
                check=('is the found information already stated in the ORIGINAL top-8 passages?'
                       if is_search(test) else 'is the found information already stated in the ORIGINAL answer?'),
                verdict=o.get('verdict'), quote=o.get('quote', ''), quote_verified=bool(o.get('quote_verified')),
                chunk_id=o.get('chunk_id') or None,
                reviewer='b2_label_pair_probe check (gold-free; model output, quote checked by code)'))
    if b2h:
        findings.extend(b2h_package.claim_findings(decision))
    state = dict(hypotheses=hypotheses, unknowns=[], unresolved_target_ids=[],
                 stopping=dict(status='plan_exhausted' if len(subquestions) < MAX_QUESTIONS else 'budget_reached',
                               reason=f'{len(subquestions)} distinct follow-up question(s), limit {MAX_QUESTIONS}'))
    return dict(subquestions=subquestions, probe_observations=observations,
                dynamic_diagnostic_state=state, diagnostic_review_findings=findings)
