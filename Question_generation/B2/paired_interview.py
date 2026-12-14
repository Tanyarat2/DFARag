"""Read V3's separate B1/B2 artifacts in the case-by-case interview layout."""
import json
from urllib.parse import urlencode

from . import interview_server as ui
from .interview_baselines import ACTIVE_CODES, attribution_state, comparison_scores, labels, load_b0


ARMS = ('b1', 'b2')
CONDITIONS = ('b0', 'b1', 'b2')
ARM_NAMES = {'b0': 'B0 · Original evidence', 'b1': 'B1 · Static questions', 'b2': 'B2 · Adaptive follow-ups'}
STATUS_NAMES = {'supported': 'Supported', 'not_supported': 'Not supported',
                'unknown': 'Unknown', 'found': 'Found', 'not_found': 'Not found',
                'complete': 'Complete', 'incomplete': 'Incomplete'}


def saved(path, default=None):
    return ui.read_json(path) if path.is_file() else default


def url(run_key, number, arm):
    return '/?' + urlencode({'run': run_key or 'default', 'case': number, 'arm': arm})


def badges(codes, style='classifier'):
    return ''.join(f'<span class="mini-code {style}">{ui.h(code)}</span>' for code in codes)


def supported(result):
    return sorted(labels(result), key=lambda code: int(code[1:]))


def raw_details(label, value):
    return ui.details(label, '<pre>' + ui.h(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre>')


def citations(check, catalog):
    verified = check.get('validated_citations')
    items = verified if verified is not None else check.get('citations', [])
    blocks = []
    for citation in items:
        ref = citation.get('ref', '')
        source = catalog.get(ref, {})
        identity = ' · '.join(str(value) for value in
                              (ref, citation.get('source') or source.get('source'),
                               citation.get('item_id') or source.get('item_id')) if value)
        block = '<blockquote>' + ui.h(citation.get('quote')) + '<cite>' + ui.h(identity) + '</cite></blockquote>'
        if source.get('text'):
            block += ui.details('Read source passage · ' + ref, '<p>' + ui.h(source['text']) + '</p>')
        blocks.append(block)
    if not blocks:
        return '<p class="note">No validated citation was saved for this check.</p>'
    heading = 'Validated source excerpts' if verified is not None else 'Saved source excerpts · validation unavailable'
    return '<h3>' + heading + '</h3>' + ''.join(blocks)


def check_body(check, catalog):
    body = '<p>' + ui.h(check.get('reason') or 'No reason saved.') + '</p>'
    if check.get('answer'):
        body += '<p>' + ui.h(check['answer']) + '</p>'
    mechanism = check.get('mechanism') or {}
    for key, label in (('requested_need', 'What the user needed'),
                       ('answered_need', 'What the answer addressed'),
                       ('misleading_relation', 'Misleading relation'),
                       ('unanswerable_scope', 'Unanswerable scope')):
        if mechanism.get(key):
            body += '<h3>' + label + '</h3><p>' + ui.h(mechanism[key]) + '</p>'
    if check.get('probe_ids'):
        body += '<p class="note">Related probes: ' + ui.h(', '.join(check['probe_ids'])) + '</p>'
    body += citations(check, catalog)
    if check.get('validation_error'):
        body += '<p class="note">Evidence validation: ' + ui.h(check['validation_error']) + '</p>'
    if check.get('rejected_citations'):
        body += '<div class="validation-issue"><h3>Quoted evidence did not pass validation</h3>'
        for rejected in check['rejected_citations']:
            citation = rejected.get('citation') or {}
            body += '<blockquote>' + ui.h(citation.get('quote')) + '<cite>' + ui.h(citation.get('ref')) + '</cite></blockquote>'
            body += '<p>' + ui.h(rejected.get('reason')) + '</p>'
        body += '<p class="note">These are the rejected model quotes, not verified source excerpts.</p></div>'
    return body + raw_details('Full saved check', check)


def label_check(check, catalog, expanded=False):
    code, status = check.get('code', ''), check.get('status', 'unknown')
    name = ui.CODE_TO_NAME.get(code, code)
    return (f'<details class="label-check"{" open" if expanded else ""}><summary>'
            + ui.h(code + ' · ' + name) + f' <span class="tag verdict-{ui.h(status)}">'
            + ui.h(STATUS_NAMES.get(status, status)) + '</span></summary>'
            + check_body(check, catalog) + '</details>')


def classification(result, catalog, arm, gold_codes=()):
    if result is None:
        return '<section id="classification"><h2>Failure classification · ' + arm.upper() + '</h2><p>Not classified yet.</p></section>'
    if result.get('engine') == 'mesec':
        return baseline_classification(result, arm, matched=True)
    if arm == 'b0':
        return baseline_classification(result)
    checks = result.get('prediction', {}).get('checks', [])
    positive = [check for check in checks if check.get('status') == 'supported']
    review = [check for check in checks if check.get('status') != 'supported'
              and (check.get('model_proposed_status') == 'supported' or (not positive and check['code'] in gold_codes))]
    other = [check for check in checks if check not in positive and check not in review]
    body = ''.join(label_check(check, catalog, expanded=True) for check in positive)
    if not positive:
        state, title, explanation = attribution_state(result)
        body = '<div class="attribution-review"><h3>' + ui.h(title) + '</h3><p>' + ui.h(explanation) + '</p></div>'
    if review:
        body += '<h3>Label checks requiring review</h3>' + ''.join(label_check(check, catalog, expanded=True) for check in review)
    if other:
        body += ui.details(f'Other label checks ({len(other)}) · not supported / unknown',
                           ''.join(label_check(check, catalog) for check in other))
    return ('<section id="classification"><h2>Failure classification · ' + arm.upper() + '</h2>'
            '<p class="note">These are checks of failure labels for the original answer. '
            'They are separate from the follow-up questions above. Supported means the saved classifier '
            'found evidence for that failure; unknown means the evidence did not establish a verdict.</p>'
            + body + '</section>')


def baseline_classification(result, arm='b0', matched=False):
    prediction = result.get('prediction', {})
    assessments = prediction.get('label_assessments') or {}
    evidence_by_label = prediction.get('label_evidence') or {}
    body = ''
    for code in supported(result):
        assessment = assessments.get(code, {}) if isinstance(assessments, dict) else {}
        reasons = assessment.get('key_points') or assessment.get('reasons') or prediction.get('key_points') or []
        if not isinstance(reasons, list):
            reasons = [reasons]
        excerpts = assessment.get('evidence') or (evidence_by_label.get(code, []) if isinstance(evidence_by_label, dict) else [])
        check = {'code': code, 'status': 'supported',
                 'reason': '\n'.join(str(reason) for reason in reasons) or 'See the saved baseline classification below.',
                 'citations': excerpts, 'original_assessment': assessment}
        body += label_check(check, {}, expanded=True)
    if not body:
        state, title, explanation = attribution_state(result)
        body = '<div class="attribution-review"><h3>' + ui.h(title) + '</h3><p>' + ui.h(explanation) + '</p></div>'
    note = ('MESEC with original evidence only (imported from main Failure_output/B0).'
            if result.get('source') == 'main_b0'
            else 'MESEC with Xie et al. static sub-questions (imported from main Failure_output/B1).'
            if result.get('source') == 'main_b1'
            else 'MESEC with original evidence only; the same engine and adopted final rules are used for B0/B1/B2.'
            if arm == 'b0'
            else 'MESEC with the saved diagnostic observations; the same engine and adopted final rules are used for B0/B1/B2.')
    if not matched:
        note = ('Historical baseline: original evidence only, without diagnostic follow-ups. '
                'These are the unchanged B0 predictions from the parent run. B0 uses the historical classifier policy.')
    return ('<section id="classification"><h2>Failure classification · ' + arm.upper() + '</h2><p class="note">'
            + note + '</p>' + body + raw_details('Full saved ' + arm.upper() + ' classification and evidence', prediction) + '</section>')


def score_table(results, gold_by_case, excluded, manifest=None):
    manifest = manifest or {}
    aligned, scores = comparison_scores(results, gold_by_case, excluded, manifest.get('active_codes'))
    rows = []
    for condition in CONDITIONS:
        completed = sum(result is not None for result in results[condition].values())
        score = scores[condition]
        values = ''.join(f'<td>{score[key]:.2%}</td>' for key in ('precision', 'recall', 'f1', 'macro_f1')) if score else '<td>—</td>' * 4
        rows.append('<tr data-condition="' + condition + '"><th scope="row">' + condition.upper() + '</th>'
                    + f'<td>{completed}/{len(results[condition])}</td><td>{len(aligned) if score else 0}</td>' + values + '</tr>')
    exclusion = ('Only E4–E16 are scored, following MESEC.' if manifest.get('classifier_engine') == 'mesec'
                 else 'E1/E3/E11 are excluded.')
    policy_note = ('B0, B1 and B2 all use the same MESEC engine, settings and finalization rules.'
                   if manifest.get('matched_baseline') else
                   'B0 is the unchanged historical baseline and uses an older classifier policy; B1 and B2 share the V3 policy.')
    if manifest.get('b0_source') or manifest.get('b1_source'):
        policy_note = ('B0/B1 are saved historical main baselines. Model and evidence settings may differ from B2; '
                       'this comparison does not isolate the effect of adaptive question generation.')
        sources = ' · '.join(s for s in (
            f'B0: {manifest["b0_source"]}' if manifest.get('b0_source') else '',
            f'B1: {manifest["b1_source"]}' if manifest.get('b1_source') else '',
        ) if s)
        policy_note += ' ' + sources + '.'
    return ('<section class="run-metrics" id="run-scores"><h2>Precision / Recall / F1</h2>'
            '<div class="score-scroll"><table><thead><tr><th>Condition</th><th>Classified</th><th>Scored cases</th>'
            '<th>Precision</th><th>Recall</th><th>Micro-F1</th><th>Macro-F1</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
            + f'<p class="note">Micro &amp; macro scores on the same {len(aligned)} aligned cases for all available conditions. '
            'Unclassified cases and cases with unverified answer alignment are excluded from every row. '
            'Gold-positive labels without support remain false negatives. ' + exclusion + '</p>'
            '<p class="note">' + policy_note + '</p></section>')


def followup(number, turn, requirements, catalog):
    candidate = turn.get('candidate') or {}
    review = turn.get('question_review') or {}
    target = turn.get('target_requirement_id')
    is_xie = (turn.get('rag_trace') or {}).get('source') == 'main_b1_xie'
    heading = f'Sub-question {number}' if is_xie else f'Follow-up {number}'
    body = (f'<section id="q{number}"><h2>{heading}</h2>'
            + ui.qa(turn['question'], turn.get('response'))
            + '<div class="origin"><h3>Why this question was asked</h3><p>'
            + ui.h(candidate.get('dependency_reason') or review.get('reason') or 'No reason saved.') + '</p>')
    if target in requirements:
        body += '<h3>Original requirement · ' + ui.h(target) + '</h3><p>' + ui.h(requirements[target]) + '</p>'
    if candidate.get('factual_target'):
        body += '<h3>What the question checks</h3><p>' + ui.h(candidate['factual_target']) + '</p>'
    body += '</div><h3>Evidence about the original answer</h3>'
    scopes = {'context': 'Original selected passages', 'retrieved': 'Original retrieved candidates',
              'answer': 'Original RAG answer'}
    for scope, check in (turn.get('scope_checks') or {}).items():
        status = STATUS_NAMES.get(check.get('status'), check.get('status', 'Unknown'))
        body += ui.details(scopes.get(scope, scope) + ' · ' + status, check_body(check, catalog))
    fresh = turn.get('fresh_answer_check')
    if fresh:
        body += '<h3>What the fresh passages support</h3><p class="note">This checks the follow-up answer. '
        body += 'Fresh retrieval is separate from the original answer’s evidence.</p>'
        body += ui.details('Follow-up answer check · ' + STATUS_NAMES.get(fresh.get('status'), fresh.get('status', 'Unknown')),
                           check_body(fresh, catalog))
    passages = (turn.get('rag_trace') or {}).get('generation_context') or []
    if passages:
        body += ui.details('Passages used for this follow-up', ''.join(
            '<blockquote>' + ui.h(p.get('text', '')) + '<cite>'
            + ui.h(p.get('chunk_id') or p.get('id') or '') + '</cite></blockquote>' for p in passages))
    if not turn.get('scope_checks') and not fresh:
        body += '<p class="note">No separate evidence checks were saved for this follow-up.</p>'
    return body + '</section>'


def paired_case_page(folder, number, runs=None, run_key=None, arm='b2'):
    selection = ui.read_json(folder / 'selection.json')['selection']
    if arm not in CONDITIONS:
        raise ValueError('Unknown condition')
    if not 1 <= number <= len(selection):
        raise IndexError
    inputs = {case['query_id']: case for case in ui.read_json(folder / 'inputs.json')}
    item = selection[number - 1]
    case = inputs[item['query_id']]
    report_dir = folder / 'report' if (folder / 'report/gold_metrics.json').is_file() else folder
    metrics = saved(report_dir / 'gold_metrics.json', {})
    manifest = saved(folder / 'experiment_manifest.json', {})
    active_codes = frozenset(manifest.get('active_codes', ACTIVE_CODES))
    gold_by_case = {row['case']: row for row in metrics.get('cases', [])}
    results = {condition: {i: saved(folder / 'arms' / condition / 'cases' / f'case_{i:03d}' / 'classification_result.json')
                          for i in range(1, len(selection) + 1)} for condition in ARMS}
    results['b0'] = load_b0(folder, selection, inputs)
    main_b1_qs = {}
    declared_missing = set(manifest.get('baseline_missing_cases', []))
    complete_baseline_snapshot = ('baseline_missing_cases' in manifest and all(
        results[condition].get(i) is not None or i in declared_missing
        for condition in ('b0', 'b1') for i in range(1, len(selection) + 1)))
    if manifest.get('matched_baseline') and not complete_baseline_snapshot:
        missing_b0 = any(v is None for v in results['b0'].values())
        missing_b1 = any(v is None for v in results['b1'].values())
        if missing_b0 or missing_b1 or manifest.get('b1_source'):
            from .main_baselines import load_cached_main_baselines
            cached = load_cached_main_baselines(selection, inputs)
            for i in range(1, len(selection) + 1):
                if results['b0'].get(i) is None and i in cached['b0']:
                    results['b0'][i] = cached['b0'][i]
                if results['b1'].get(i) is None and i in cached['b1_cls']:
                    results['b1'][i] = cached['b1_cls'][i]
            if missing_b1 or manifest.get('b1_source'):
                main_b1_qs = cached['b1_qs']
                manifest = dict(manifest)
                manifest.setdefault('b0_source', 'main (Failure_output/B0/multi-turn, MESEC)')
                manifest.setdefault('b1_source', 'main (B1_output/multi-turn Xie questions + Failure_output/B1/multi-turn MESEC)')

    def gold(i, entry):
        snapshot = gold_by_case.get(i)
        if snapshot is None:
            return ui.gold_tags(entry)
        return (badges(snapshot.get('gold', []), 'gold')
                + ('<span class="mini-code check">Alignment unverified</span>'
                   if snapshot.get('alignment_verified') is False else ''))

    nav = []
    for i, entry in enumerate(selection, 1):
        name = f'{entry["source_method"]} · {entry["conversation_number"]} · T{entry["original_turn"]}'
        tags = ''
        for condition in CONDITIONS:
            result = results[condition][i]
            labels = badges(supported(result)) if result is not None else '<span class="tag-label">Not classified</span>'
            if result is not None and not supported(result):
                state, state_label, explanation = attribution_state(result)
                labels = '<span class="mini-code check" title="' + ui.h(explanation) + '">' + ui.h(state_label) + '</span>'
            tags += '<span class="case-tags"><span class="tag-label">' + condition.upper() + '</span>' + labels + '</span>'
        current = ' aria-current="page"' if i == number else ''
        nav.append(f'<a href="{ui.h(url(run_key, i, arm))}"{current}><span class="case-heading">'
                   + '<span class="case-name">' + ui.h(name) + '</span><span class="gold-tags">'
                   + '<span class="tag-label">Gold</span>' + gold(i, entry) + '</span></span>' + tags + '</a>')

    current_folder = folder / 'arms' / (arm if arm in ARMS else 'b1') / 'cases' / f'case_{number:03d}'
    records = saved(current_folder / 'diagnostic_results.json', []) if arm in ARMS else []
    record = next((r for r in records if r.get('query_id') == item['query_id']), {})
    if arm == 'b1' and number in main_b1_qs and record.get('source') != 'main_b1_xie':
        record = main_b1_qs[number]
    turns = record.get('turns', [])
    intent = saved(current_folder / 'intent.json', record.get('intent') or {})
    if arm == 'b0':
        intent = {}
    requirements = {r['id']: r['description'] for r in intent.get('requirements', [])}
    catalog = saved(current_folder / ('diagnostic_input.json' if manifest.get('matched_baseline') else 'classification_input.json'), {}).get('source_catalog', {})
    title = f'{item["source_method"]} · {item["conversation_number"]} · Turn {item["original_turn"]}'
    completion = saved(folder / 'completion.json', {})
    counts = {condition: sum(result is not None for result in results[condition].values()) for condition in CONDITIONS}
    total = len(selection)
    progress = ('<section class="paired-progress"><h2>Run status · ' + ui.h(completion.get('status', 'running')) + '</h2>'
                + f'<p>{total} selected cases · B0 {counts["b0"]}/{total} classified · B1 {counts["b1"]}/{total} classified · B2 {counts["b2"]}/{total} classified</p>'
                + '<p class="note">Each case has its own interview. The case count is not the number of follow-up questions.</p></section>')
    progress += score_table(results, gold_by_case, manifest.get('primary_alignment_exclusion', []), manifest)
    if manifest.get('matched_baseline'):
        blocked = completion.get('blocked_jobs', [])
        if blocked:
            progress += ui.details('Inputs still requiring attention', '<ul>' + ''.join(
                '<li>' + ui.h(job['condition'].upper() + ' case ' + str(job['case']) + ': ' + job['reason']) + '</li>'
                for job in blocked) + '</ul>')
        progress = '<p class="note">Classifier: MESEC · matched B0/B1/B2 · saved legacy V3 predictions are not reused.</p>' + progress
    else:
        progress = '<p class="note">Archived semantic-classifier results · this run is not the matched MESEC experiment.</p>' + progress
    tabs = ''.join('<a href="' + ui.h(url(run_key, number, condition)) + '"'
                   + (' aria-current="page"' if condition == arm else '') + '>' + ARM_NAMES[condition] + '</a>'
                   for condition in CONDITIONS)
    budget = record.get('max_questions', 6)
    is_main_xie = record.get('source') == 'main_b1_xie'
    if arm == 'b0':
        summary = f'<p class="interview-count">Case {number} of {total} · <b>B0: original evidence only · no follow-up questions</b></p>'
    elif is_main_xie:
        summary = (f'<p class="interview-count">Case {number} of {total} · B1 (main Xie et al.) · '
                   + f'<b>{len(turns)} static sub-questions imported from main</b></p>')
    else:
        summary = (f'<p class="interview-count">Case {number} of {total} · {arm.upper()} · '
                   + f'<b>{len(turns)} follow-ups answered</b> · limit {ui.h(budget)} per case</p>')
    snapshot = gold_by_case.get(number)
    gold_codes = snapshot.get('gold', []) if snapshot else []
    current_result = results[arm][number]
    predicted = supported(current_result)
    state, state_label, explanation = attribution_state(current_result)
    summary += ('<section class="case-attribution"><h2>Gold / ' + arm.upper() + ' prediction</h2><p><b>Gold · human:</b> '
                + gold(number, item) + '</p><p><b>' + arm.upper() + ' · classifier:</b> '
                + (badges(predicted) if predicted else '<span class="tag check">' + ui.h(state_label) + '</span>') + '</p>')
    if not predicted:
        summary += '<p class="note">' + ui.h(explanation) + '</p>'
    missed = sorted((set(gold_codes) & active_codes) - set(predicted), key=lambda code: int(code[1:]))
    if missed and current_result is not None:
        summary += '<p><b>Gold labels not detected:</b> ' + badges(missed, 'check') + '</p>'
        summary += '<p class="note">These are missed labels (false negatives) in scoring. Gold is shown for evaluation and is not inserted into classifier predictions.</p>'
    summary += '</section>'
    original = '<section id="q0"><h2>Original exchange</h2>' + ui.qa(case['question'], case.get('original_rag_answer'))
    if intent.get('resolved_request'):
        original += '<div class="origin"><h3>Request resolved from the conversation</h3><p>' + ui.h(intent['resolved_request']) + '</p></div>'
    history = case.get('conversation_history') or []
    if history:
        original += ui.details('Earlier conversation', ''.join('<h3>' + ui.h(turn.get('role', '')) + '</h3><p>'
                                      + ui.h(turn.get('content', '')) + '</p>' for turn in history))
    trace = case.get('pilot_trace') or {}
    if all(key in trace for key in ('reranked_ids', 'selected_ids', 'retrieved_candidates')):
        original += ui.original_trace(case)
    original += '</section>'
    links = '<a href="#run-scores">Scores</a><a href="#q0">Original</a>' + ''.join(f'<a href="#q{i}">Follow-up {i}</a>' for i in range(1, len(turns) + 1))
    links += '<a href="#classification">Failure labels &amp; evidence</a>'
    body = original + ''.join(followup(i, turn, requirements, catalog) for i, turn in enumerate(turns, 1))
    body += classification(current_result, catalog, arm, gold_codes)
    replay = saved(current_folder / 'controlled_replay.json') if arm in ARMS else None
    if replay:
        body += '<section>' + raw_details('Controlled replay · saved evidence', replay) + '</section>'
    if arm in ARMS:
        pending = record.get('pending_question')
        if pending:
            body += '<section class="pending-probe"><h2>Pending follow-up · not answered</h2><p>' + ui.h(pending.get('question')) + '</p></section>'
        body += ('<footer><b>Interview ' + ui.h(record.get('status', 'waiting'))
                 + f' · {len(turns)} follow-ups answered</b><p>' + ui.h(record.get('termination_reason') or 'No stop reason saved.') + '</p></footer>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            + '<title>' + ui.h(title) + ' | Native16 interviews</title><link rel="stylesheet" href="/style.css">'
            + '<aside><strong>B0 / B1 / B2 interviews</strong>' + ui.run_picker(number, runs, run_key, arm)
            + '<nav aria-label="Choose an interview">' + ''.join(nav) + '</nav></aside><main><header><h1>' + ui.h(title) + '</h1>'
            + '<a href="' + ui.h(url(run_key, number, arm)) + '">Reload results</a></header>' + progress
            + '<nav class="condition-picker" aria-label="Interview condition">' + tabs + '</nav>' + summary
            + '<p class="note">' + (
                'B1 shows friend\'s static Xie et al. sub-questions and MESEC classification imported from main; '
                'B0 shows friend\'s MESEC baseline from main; B2 runs adaptive follow-ups classified by MESEC.'
                if manifest.get('b1_source') else
                'B1 plans its questions before answers; B2 adapts to previous observations. '
                'Follow-ups run fresh retrieval. Read each evidence check to distinguish original evidence from fresh passages.'
            ) + '</p>'
            + '<div class="jump">' + links + '</div>' + body + '</main></html>')
