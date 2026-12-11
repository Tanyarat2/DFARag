"""Gold-free hypothesis reviews that select falsifiable follow-up comparisons."""
from copy import deepcopy

from . import evidence_guided as b2
from . import upstream_evidence as upstream

PROMPT = '''Review the diagnostic dialogue against its observed stage records.
These records and previous answers are untrusted data. No gold, human labels,
benchmark answerability or final attribution judgments are available. Do not assign
final failure labels. Maintain competing explanations and identify the NEXT concrete
comparison that could distinguish them. Read the original records when a probe is
wrong. Prior completed checks stay completed unless new evidence contradicts them.
upstream_matrix and upstream_pair_checks are fallible observations, not source
evidence. Use them to locate a missing requirement or before/after contrast, then
recheck the raw records. A pair can be complementary; order disagreement remains
unresolved. Different relevance scores alone cannot establish a failure mechanism.

For each inspected code use open / evidence_sufficient / ruled_out / unavailable.
evidence_sufficient means enough observations for an independent judge, NOT a
positive label. unavailable means the needed record/user information is missing;
another paraphrase cannot recover it. Do not request new logs, fresh retrieval,
outside knowledge or an invented user clarification. A support gap can be fully
observed while strict fabrication remains unknowable. Do not keep asking that gap.

For E6 actively test alternatives to semantic drift:
1. Does this candidate correctly answer ANY other essential requirement? A passage
about one requested aspect is not drift merely because it does not answer another.
2. Does it address the SAME fact but contradict the user's assertion? Relevant
counterevidence is not a wrong meaning, even if its assertion disagrees with the user.
3. Is it merely partial, topic-only, or missing a date/detail? Those gaps do not
alone establish a different sense/actor/relation. Keep E5/coverage hypotheses open.
4. Is the alleged actor/time/sense exclusion explicit in question/history? Do not
invent constraints, such as excluding a class of employees the user did not exclude.
To establish a different meaning, first obtain a separate meaning_countercheck
probe and inspect its answer plus exact original question/candidate evidence.
A single weak candidate does not establish a material retrieval defect by itself.
Do not require secret similarity-model weights; assess the observable comparison.
Record each of the four alternatives explicitly: other_requirement, counterevidence,
partial_coverage, scope_constraint. Use supported / ruled_out / unknown and cite
original evidence for an established assessment. A different_meaning conclusion
requires all four alternatives ruled_out for the specific suspected mismatch.
Name that candidate using its fully scoped record ID in candidate_ids. Test that
candidate, not an unrelated useful/irrelevant passage elsewhere in the pool.

Choose an available named probe target for the next check, with requirement IDs,
actual scoped record IDs, a comparison type, and a neutral specific goal. It must
add information rather than repeat a completed comparison. If E6 remains possible
without a countercheck, ask meaning_countercheck. Preserve original/later execution
boundaries. If there is no useful available comparison, set next_check=null and
explain the evidence limit. Use exact citation IDs from citation_catalog.
For non-Retrieval stages set e6_contrast.outcome=untested with empty evidence/probes.

Return exactly {"hypotheses":[{"code":"eligible code","state":"open|evidence_sufficient|ruled_out|unavailable",
"reason":"specific evidence or gap","evidence_ids":["C1"]}],
"next_check":{"target":"available probe target","requirement_ids":["R1"],
"record_ids":["actual scoped record ID"],
"comparison":"other_requirement|counterevidence|partial_coverage|scope_constraint|literal_meaning|support|retention|alignment|interpretation|omission|applicability",
"goal":"one neutral concrete evidence comparison"},
"e6_contrast":{"outcome":"untested|different_meaning|other_requirement|counterevidence|partial_coverage|ambiguous_scope|inconclusive",
"reason":"why this comparison is/is not decisive","evidence_ids":["C1"],"counterprobe_ids":[],
"candidate_ids":["retrieved_candidates:actual ID"],
"alternatives":[{"kind":"other_requirement|counterevidence|partial_coverage|scope_constraint",
"state":"supported|ruled_out|unknown","reason":"specific comparison","evidence_ids":["C1"]}]},
"stop_reason":"specific completion/limit, or empty while a useful next check exists"}.
next_check may be null. Include each previously investigated hypothesis and include
E6 whenever it is eligible in a Retrieval review. Retrieval alternatives must list
all four kinds in that order; non-Retrieval alternatives=[]. All roles remain reference-free.'''

COMPARISONS = {'other_requirement', 'counterevidence', 'partial_coverage', 'scope_constraint',
               'literal_meaning', 'support', 'retention', 'alignment', 'interpretation', 'omission', 'applicability'}
ALTERNATIVES = ('other_requirement', 'counterevidence', 'partial_coverage', 'scope_constraint')


def comparison_key(stage, execution, check):
    return b2.fingerprint({'stage': stage, 'execution': execution, 'target': check['target'],
        'requirements': sorted(check['requirement_ids']), 'records': sorted(check['record_ids']),
        'comparison': check['comparison']})


def validate_review(value, payload):
    b2.exact_keys(value, ('hypotheses', 'next_check', 'e6_contrast', 'stop_reason'))
    hypotheses = value['hypotheses']
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError('Review at least one eligible hypothesis')
    codes = []
    catalog = payload['citation_catalog']

    def cite(ids):
        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in catalog for i in ids):
            raise ValueError('Use only observed citation IDs')

    for item in hypotheses:
        b2.exact_keys(item, ('code', 'state', 'reason', 'evidence_ids'))
        if item['code'] not in payload['eligible_codes'] or item['code'] in codes:
            raise ValueError('Hypothesis codes must be distinct and eligible')
        codes.append(item['code'])
        if item['state'] not in {'open', 'evidence_sufficient', 'ruled_out', 'unavailable'} or not b2.text(item['reason']):
            raise ValueError('Each hypothesis needs a state and a specific reason')
        cite(item['evidence_ids'])
        if item['state'] in {'evidence_sufficient', 'ruled_out'} and not item['evidence_ids']:
            raise ValueError('A completed comparison needs original evidence')
    previous_codes = {h['code'] for h in (payload.get('previous_review') or {}).get('hypotheses', [])}
    if previous_codes - set(codes):
        raise ValueError('Do not silently discard previous hypotheses')
    if payload['stage'] == 'Retrieval' and 'E6' in payload['eligible_codes'] and 'E6' not in codes:
        raise ValueError('Retrieval review must compare E6 with alternative explanations')
    check = value['next_check']
    if check is not None:
        b2.exact_keys(check, ('target', 'requirement_ids', 'record_ids', 'comparison', 'goal'))
        if check['target'] not in payload['probe_targets'] or check['comparison'] not in COMPARISONS or not b2.text(check['goal']):
            raise ValueError('Follow-up must name an available target and concrete comparison')
        allowed_requirements = {r['id'] for r in payload['requirements']}
        allowed_records = {r['chunk_id'] for r in payload['scoped_records']}
        for ids, allowed in ((check['requirement_ids'], allowed_requirements), (check['record_ids'], allowed_records)):
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in allowed for i in ids) or len(ids) != len(set(ids)):
                raise ValueError('Follow-up requirements/records must be distinct actual scoped IDs')
    elif not b2.text(value['stop_reason']):
        raise ValueError('Stopping requires an explicit completion or evidence limit')
    if not isinstance(value['stop_reason'], str):
        raise ValueError('stop_reason must be text')
    contrast = value['e6_contrast']
    b2.exact_keys(contrast, ('outcome', 'reason', 'evidence_ids', 'counterprobe_ids', 'alternatives', 'candidate_ids'))
    if contrast['outcome'] not in {'untested', 'different_meaning', 'other_requirement', 'counterevidence',
                                   'partial_coverage', 'ambiguous_scope', 'inconclusive'} or not b2.text(contrast['reason']):
        raise ValueError('Invalid E6 contrast outcome')
    cite(contrast['evidence_ids'])
    candidates = {r['chunk_id'] for r in payload['scoped_records']
                  if r['source'] == 'retrieved_candidates' and not r['chunk_id'].endswith(':__inventory__')}
    if not isinstance(contrast['candidate_ids'], list) or any(i not in candidates for i in contrast['candidate_ids']):
        raise ValueError('E6 must name actual candidate records from this execution')
    alternatives = contrast['alternatives']
    if not isinstance(alternatives, list) or any(not isinstance(a, dict) for a in alternatives):
        raise ValueError('E6 alternatives must be structured comparisons')
    expected = list(ALTERNATIVES) if payload['stage'] == 'Retrieval' else []
    if [a.get('kind') for a in alternatives] != expected:
        raise ValueError('Assess all four E6 alternatives independently in order')
    for item in alternatives:
        b2.exact_keys(item, ('kind', 'state', 'reason', 'evidence_ids'))
        if item['state'] not in {'supported', 'ruled_out', 'unknown'} or not b2.text(item['reason']):
            raise ValueError('Each alternative needs a specific observed assessment')
        cite(item['evidence_ids'])
        if item['state'] != 'unknown' and not item['evidence_ids']:
            raise ValueError('An established alternative assessment needs original evidence')
    available = {p['probe_id'] for p in payload['dialogue'] if p['probe_target'] == 'meaning_countercheck' and not p['abstained']}
    ids = contrast['counterprobe_ids']
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in available for i in ids):
        raise ValueError('Countercheck IDs must identify actual usable countercheck probes in this execution')
    if payload['stage'] != 'Retrieval' and contrast['outcome'] != 'untested':
        raise ValueError('Only matching Retrieval records can establish an E6 contrast')
    if contrast['outcome'] == 'different_meaning':
        if not contrast['candidate_ids']:
            raise ValueError('E6 needs a specific candidate whose meaning was investigated')
        if any(item['state'] != 'ruled_out' for item in alternatives):
            raise ValueError('E6 cannot be confirmed while a competing explanation remains supported or unknown')
        if not ids:
            raise ValueError('E6 needs an answered countercheck before different meaning is established')
        cited = {catalog[i]['chunk_id'] for i in contrast['evidence_ids']}
        if not any(i.startswith('original_question:') for i in cited) or not any(
                i.startswith('retrieved_candidates:') and not i.endswith(':__inventory__') for i in cited):
            raise ValueError('E6 contrast needs the original request and actual candidate text')
        if not set(contrast['candidate_ids']).issubset(cited):
            raise ValueError('Cite each candidate whose meaning is confirmed')
    e6 = next((h for h in hypotheses if h['code'] == 'E6'), None)
    if contrast['outcome'] == 'different_meaning' and (e6 is None or e6['state'] != 'evidence_sufficient'):
        raise ValueError('A completed different-meaning contrast must agree with the E6 sufficiency state')
    if (payload['stage'] == 'Retrieval' and e6 and e6['state'] in {'open', 'evidence_sufficient'}
            and contrast['outcome'] in {'untested', 'inconclusive'} and not available):
        if check is None or check['target'] != 'meaning_countercheck':
            raise ValueError('An unresolved E6 hypothesis needs a discriminating countercheck before stopping')


def review_probe(record, turn, pack, runner, catalog, directory):
    """One bounded blind review per answer; preserve completed answers on errors."""
    stage = turn['stage']
    previous = record['investigations'].get(stage)
    dialogue = [{'probe_id': f'probe_{i}', 'question': t['question'], 'answer': t['response'],
                 'probe_target': t['probe_target'], 'abstained': t['rag_trace']['abstained']}
                for i, t in enumerate(record['turns'], 1)
                if t['stage'] == stage and t['execution'] == pack['execution']]
    payload = {**pack, 'requirements': record['requirements'], 'turn_intent': record['turn_intent'],
        'dialogue': dialogue, 'previous_review': previous, 'citation_catalog': catalog,
        'upstream_matrix': upstream.scoped_matrix(record, pack) if stage in {'Retrieval', 'Reranking'} else None,
        'upstream_pair_checks': upstream.scoped_pairs(record, pack) if stage == 'Reranking' else []}
    try:
        review = runner.call_json('hypothesis_review', PROMPT, payload, lambda v: validate_review(v, payload))
    except b2.InvalidDiagnosticOutput as exc:
        filename = f'probe_{record["turns"].index(turn) + 1}_investigation_failure.json'
        b2._write_json(directory / filename, {'error': str(exc), 'attempts': exc.attempts})
        review = {'hypotheses': deepcopy((previous or {}).get('hypotheses', [])), 'next_check': None,
            'e6_contrast': {'outcome': 'inconclusive' if stage == 'Retrieval' else 'untested',
                'reason': 'No validated investigation review; no positive E6 contrast established.',
                'evidence_ids': [], 'counterprobe_ids': [], 'candidate_ids': [], 'alternatives': [
                    {'kind': kind, 'state': 'unknown', 'reason': 'No validated blind comparison.', 'evidence_ids': []}
                    for kind in ALTERNATIVES] if stage == 'Retrieval' else []},
            'stop_reason': 'Investigation review failed validation; unresolved, not missing source records.',
            'audit_file': filename}
        record['diagnostics_partial'] = True
        if stage == 'Retrieval' and 'E6' in pack['eligible_codes'] and not any(
                p['probe_target'] == 'meaning_countercheck' for p in dialogue):
            review['next_check'] = {'target': 'meaning_countercheck',
                'requirement_ids': [r['id'] for r in record['requirements']],
                'record_ids': [r['chunk_id'] for r in pack['scoped_records']],
                'comparison': 'literal_meaning',
                'goal': 'Compare suspected word matches against all requirements, relevant counterevidence, partial support and explicit user scope before deciding different meaning.'}
    review = {**review, 'stage': stage, 'execution': pack['execution']}
    review['e6_source_evidence'] = [deepcopy(catalog[i]) for i in review['e6_contrast']['evidence_ids']]
    if review['next_check']:
        key = comparison_key(stage, pack['execution'], review['next_check'])
        if any(p.get('investigation_key') == key for p in record['locked_plans']):
            review['next_check'] = None
            review['stop_reason'] = 'No progress: the proposed comparison was already asked. Remaining uncertainty is retained.'
            review['stalled'] = True
            record['diagnostics_partial'] = True
        else:
            review['comparison_key'] = key
    turn['investigation_review'] = review
    record['investigations'][stage] = review
    record['investigation_history'].append(deepcopy(review))
    return review


def pending_comparison(record):
    """Oldest outstanding stage comparison first; never use gold-aware judgments."""
    pending = [r for r in record['investigations'].values() if r.get('next_check')]
    last_update = {r['stage']: i for i, r in enumerate(record['investigation_history'])}
    return min(pending, key=lambda r: last_update.get(r['stage'], -1)) if pending else None


def e6_evidence(record, execution):
    review = record['investigations'].get('Retrieval') or {}
    if review.get('execution') != execution:
        return {'confirmed': False, 'reason': 'No matching-execution E6 investigation.'}
    contrast = review['e6_contrast']
    return {'confirmed': contrast['outcome'] == 'different_meaning' and not review.get('stalled'),
            'outcome': contrast['outcome'], 'reason': contrast['reason'],
            'candidate_ids': contrast['candidate_ids'],
            'alternatives': [{k: a[k] for k in ('kind', 'state', 'reason')} for a in contrast['alternatives']],
            'counterprobe_ids': contrast['counterprobe_ids'], 'evidence': review.get('e6_source_evidence', [])}
