"""Browse saved B2 pilot interviews locally, including in-progress checkpoints."""
import argparse
import hashlib
import json
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from failure_classification.errorclassification.taxonomy.labels import CODE_TO_NAME, CODE_TO_STAGE
from .mesec_adapter import predicted_labels
from .annotation_gold import gold_vote_summary
from .interview_classification import classification_comparison


DEFAULT_RUN = Path('outputs/question_generation/b2_followup_pilot_v1')
STATUS = {'supported': 'Supported', 'contradicted': 'Contradicted',
          'insufficient_evidence': 'Too little evidence'}
REVIEW_STATUS = {'established': 'Established', 'check': 'Still open', 'against': 'Evidence against'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def h(value):
    return escape(str(value)) if value is not None else ''


def details(label, body):
    return f'<details><summary>{h(label)}</summary>{body}</details>'


def qa(question, answer):
    return (f'<div class="qa"><div><h3>Question</h3><p lang="en">{h(question)}</p></div>'
            f'<div><h3>RAG answer</h3><p lang="en">{h(answer or "Waiting for an answer")}</p></div></div>')


def evidence(items):
    return ''.join(f'<blockquote>{h(e["quote"])}<cite>{h(e["chunk_id"])}</cite></blockquote>' for e in items)


def review_key(case, turn):
    # A different original context, answer or verification needs a fresh review.
    inputs = [case.get(k) for k in ('query_id', 'question', 'original_rag_answer',
                                     'conversation_history', 'generation_context', 'pilot_trace')]
    inputs.extend(turn.get(k) for k in ('question', 'response', 'evidence_verification'))
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def failure_tags(case, turn, reviews, pending):
    heading = '<div class="failure"><h3>What this tells us about the original failure</h3>'
    if pending:
        return heading + '<p>Waiting for the answer and its evidence check.</p></div>'
    if not turn.get('evidence_verification'):
        return heading + '<p>No separate evidence check was saved for this follow-up. Case-level classifications are shown separately.</p></div>'
    note = reviews.get(review_key(case, turn))
    if not note:
        # The verifier checks the follow-up answer. Its verdict is never a diagnosis of the original.
        targets = {'claim_verification_questions': ('E10', 'E13'), 'missing_information_questions': ('E12',)}
        suggestions = ' '.join(code_tag(c) for c in targets.get(turn.get('category'), ()))
        return (heading + '<b class="tag neutral">Awaiting review</b> '
                + suggestions + '<p>Suggested checks based on the question type. Compare the original '
                'answer with the passage evidence below before assigning a code.</p></div>')
    state = note['status']
    rows = [f'<b class="tag {h(state)}">{h(REVIEW_STATUS[state])}</b>']
    rows.extend(code_tag(code) for code in note['codes'])
    body = ' '.join(rows) + f'<p>{h(note["reason"])}</p>'
    citations = turn['evidence_verification']['claims']
    excerpts = [citations[c]['evidence'][e] for c, e in note['citations']]
    sources = f'<h3>From the original answer</h3><blockquote>{h(note["original_quote"])}</blockquote>'
    if excerpts:
        sources += '<h3>From the selected passages</h3>' + evidence(excerpts)
    return heading + body + details('Evidence for this tag', sources) + '</div>'


def code_tag(code):
    return f'<span class="code">{h(CODE_TO_STAGE[code])} · {h(code)} {h(CODE_TO_NAME[code])}</span>'


def findings(turn):
    review = turn.get('evidence_verification') or {}
    parts = []
    for claim in review.get('claims', []):
        state = claim['status']
        checked = f'<p>{h(claim["explanation"])}</p>' + evidence(claim.get('evidence', []))
        parts.append(f'<li><b class="tag {h(state)}">{h(STATUS.get(state, state))}</b> '
                     f'{h(claim["claim"])}{details("Read the evidence", checked)}</li>')
    body = ('<ul class="claims">' + ''.join(parts) + '</ul>' if parts
            else '<p class="note">This answer has no saved evidence check yet.</p>')
    gaps = review.get('unresolved') or []
    if gaps:
        body += '<h3>Still unclear</h3><ul>' + ''.join(f'<li>{h(g)}</li>' for g in gaps) + '</ul>'
    trace = turn.get('rag_trace') or {}
    passages = trace.get('generation_context') or []
    if passages:
        excerpts = ''.join('<blockquote>' + h(p.get('text', '')) + '<cite>'
                           + h(p.get('chunk_id') or p.get('id') or '') + '</cite></blockquote>'
                           for p in passages)
        body += details('Passages used for this follow-up', excerpts)
    cited = trace.get('answer_evidence', [])
    if cited:
        body += details('Passages cited by the answer', evidence(cited))
    return body


def probe(number, turn, earlier, case, reviews, pending=False):
    review = turn.get('question_review') or turn.get('review') or {}
    source = turn.get('question_source') or {}
    idx = source.get('answer_turn')
    quote = source.get('quote')
    if type(idx) is int and 0 <= idx < len(earlier) and quote and quote in earlier[idx]:
        origin = 'original answer' if idx == 0 else f'answer to follow-up {idx}'
        anchor = f'<h3>Words that led to this question · <a href="#q{idx}">{origin}</a></h3><blockquote>{h(quote)}</blockquote>'
    elif source:
        anchor = '<p class="note">The planner gave a reason below without quoting an earlier answer.</p>'
    else:
        prev = 'original answer' if number == 1 else f'answer to follow-up {number-1}'
        anchor = (f'<h3>Earlier reply · <a href="#q{number-1}">{prev}</a></h3><blockquote>{h(earlier[-1])}</blockquote>'
                  '<p class="note">This run saved the full reply. The planner did not mark an exact quote.</p>')
    reason = source.get('reason') or review.get('reason')
    reason_label = 'Why the planner asked' if source else 'Why the reviewer accepted this question'
    plan = source.get('diagnostic_plan')
    plan_html = ''
    if plan:
        extra = ''
        if plan.get('issue_type'):
            extra += f'<h3>Problem facet</h3><p><b class="tag neutral">{h(plan["issue_type"].replace("_", " "))}</b></p>'
        if plan.get('competing_hypotheses'):
            items = ''.join(f'<li>{h(item)}</li>' for item in plan['competing_hypotheses'])
            extra += f'<h3>Competing explanations being separated</h3><ul>{items}</ul>'
        plan_html = (
            extra
            + '<h3>Original claim or requirement</h3><blockquote>' + h(plan['original_target']['quote']) + '</blockquote>'
            '<h3>What is still unclear</h3><p>' + h(plan['unresolved']) + '</p>'
            '<h3>New evidence this question seeks</h3><p>' + h(plan['expected_new_evidence']) + '</p>'
            '<h3>How the answer helps</h3><p>' + h(plan['decision_change']) + '</p>')
    return (f'<section id="q{number}"><h2>Follow-up {number}</h2>{qa(turn["question"], turn.get("response"))}'
            + failure_tags(case, turn, reviews, pending)
            + f'<div class="origin">{anchor}<h3>{reason_label}</h3><p>{h(reason or "No reason recorded.")}</p>'
            f'<h3>What the question checks</h3><p>{h(review.get("factual_target") or "No target recorded.")}</p>{plan_html}</div>'
            '<h3>What the selected passages support</h3>'
            + ('<p>Waiting for the answer and evidence check.</p>' if pending else findings(turn)) + '</section>')


def ledger_section(folder, number):
    path = folder / 'cases' / f'case_{number:03d}' / 'diagnostic_ledger.json'
    if not path.is_file():
        return ''
    try:
        ledger = read_json(path)
    except (json.JSONDecodeError, OSError):
        return ''
    status_style = {'supported': 'established', 'ruled_out': 'against', 'unresolved': 'check'}
    status_label = {'supported': 'Supported', 'ruled_out': 'Ruled out', 'unresolved': 'Unresolved'}
    stages_html = []
    for stage in ('Retrieval', 'Reranking', 'Generation'):
        check = (ledger.get('stage_checks') or {}).get(stage)
        if not isinstance(check, dict):
            continue
        st = check.get('status', 'unresolved')
        ev_items = ''.join(
            f'<blockquote>{h(e.get("quote") or "(collection-level observation)")}'
            f'<cite>{h(e.get("source"))}{(" · " + h(e["item_id"])) if e.get("item_id") else ""}</cite></blockquote>'
            for e in check.get('evidence') or []
        )
        stages_html.append(
            f'<div class="stage-check"><h3>{h(stage)} · '
            f'<b class="tag {h(status_style.get(st, "check"))}">{h(status_label.get(st, st))}</b></h3>'
            f'<p>{h(check.get("finding"))}</p>'
            f'<p class="note">{h(check.get("decision_basis"))}</p>'
            + (details('Original-trace evidence', ev_items) if ev_items else '') + '</div>'
        )
    links_html = ''.join(
        f'<li><b>{h(link.get("probe_id"))}</b> ({h(", ".join(link.get("facet_ids") or []))}): '
        f'{h(link.get("relation_to_original_answer"))}'
        + (' <b class="tag check">Follow-up-only behavior</b>' if link.get('follow_up_only_behavior') else '')
        + '</li>'
        for link in ledger.get('probe_links') or []
    )
    policy = ledger.get('follow_up_trace_policy') or {}
    scope_note = ('Follow-ups ran fresh retrieval; round-2 traces are kept separate from original round-1 evidence.'
                  if policy.get('fresh_retrieval_used')
                  else 'Follow-ups ran on frozen original generator passages; no fresh retrieval was executed.')
    return (
        '<section id="ledger"><h2>Original 3-Stage Trace Evidence Ledger</h2>'
        f'<p class="note">{h(scope_note)}</p>'
        + ''.join(stages_html)
        + (f'<h3>Probe-to-original links</h3><ul>{links_html}</ul>' if links_html else '')
        + '</section>'
    )


def original_trace(case):
    trace = case.get('pilot_trace') or {}
    if not trace:
        return ''
    ranked = {key: i for i, key in enumerate(trace['reranked_ids'], 1)}
    selected = {key: i for i, key in enumerate(trace['selected_ids'], 1)}
    rows = []
    for i, passage in enumerate(trace['retrieved_candidates'], 1):
        key = passage['chunk_id']
        rows.append(details(f'{i}. {passage.get("title") or key} · rerank {ranked.get(key, "—")} · selected {selected.get(key, "—")}',
                            f'<cite>{h(key)}</cite><p>{h(passage["text"])}</p>'))
    return details('Original passages and their ranks',
                   f'<h3>Original search query</h3><p>{h(trace.get("executed_query") or "Unavailable")}</p>'
                   '<p class="note">Passages appear in retrieval order. The selected rank shows the order sent to the answer model.</p>'
                   + ''.join(rows))


def sidebar_tags(case, record, reviews):
    codes = {}
    priority = {'against': 0, 'check': 1, 'established': 2}
    for turn in record.get('turns', []):
        note = reviews.get(review_key(case, turn))
        if note:
            for code in note['codes']:
                state = note['status']
                if code not in codes or priority[state] > priority[codes[code]]:
                    codes[code] = state
    return ''.join(
        f'<span class="mini-code {h(codes[code])}" title="{h(code + " " + CODE_TO_NAME[code] + " · " + REVIEW_STATUS[codes[code]])}">{h(code)}</span>'
        for code in sorted(codes, key=lambda code: int(code[1:]))
    )


def classifier_sidebar_tags(folder, number, filename='classification_result.json'):
    """Show the saved case-level classifier output, separate from question reviews."""
    path = folder / 'cases' / f'case_{number:03d}' / filename
    if not path.is_file():
        return '<span class="tag-label">Not classified</span>' if filename == 'classification_result.json' else ''
    try:
        saved = read_json(path)
        prediction = saved.get('prediction') or {}
    except (json.JSONDecodeError, OSError):
        return '<span class="tag-label">Classifier result unavailable</span>'
    codes = predicted_labels(prediction)
    if not codes:
        status = prediction.get('attribution_status') or prediction.get('verification_status') or 'needs_review'
        label = ('No failure attributed' if status in {'no_failure', 'no_supported_failure', 'no_failures'}
                 else 'No supported failure' if status == 'complete' else 'Needs review')
        return f'<span class="mini-code classifier" title="{h(status.replace("_", " "))}">{h(label)}</span>' + classifier_coverage_tags(folder, number, saved, prediction)
    labels = []
    for code in sorted(codes, key=lambda value: int(value[1:]) if value[1:].isdigit() else 999):
        labels.append(
            f'<span class="mini-code classifier" title="{h(CODE_TO_NAME.get(code, code))}">{h(code)}</span>')
    return ''.join(labels) + classifier_coverage_tags(folder, number, saved, prediction)


def classifier_coverage_tags(folder, number, saved, prediction):
    if saved.get('engine') == 'failure_classification':
        # Published native results carry the diagnostics from the frozen run.
        findings = (prediction.get('pipeline_diagnostics') or {}).get('findings') or {}
        unknown = [code for code, finding in findings.items()
                   if isinstance(finding, dict) and finding.get('status') == 'unknown']
        return ('<span class="mini-code check">' + h('/'.join(unknown))
                + ': insufficient evidence</span>') if unknown else ''
    from failure_classification.errorclassification.evidence.assessment import pipeline_diagnostics
    path = folder / 'cases' / f'case_{number:03d}' / 'classification_input.json'
    tags = []
    engine = saved.get('engine') or prediction.get('classifier_engine') or 'legacy'
    defect = prediction.get('answer_defect') or {}
    if defect.get('status') == 'no_defect':
        tags.append('<span class="mini-code against">Answer supported</span>')
    if engine == 'mesec':
        diag = (prediction.get('pipeline_diagnostics') or {}).get('findings') or {}
        unknown = [code for code, finding in diag.items() if isinstance(finding, dict) and finding.get('status') == 'unknown']
        if unknown:
            tags.append(f'<span class="mini-code check">{h("/".join(unknown))}: insufficient evidence</span>')
    elif path.exists():
        case = read_json(path)
        identities = {hashlib.sha256(json.dumps([case, saved['model'], passes], sort_keys=True).encode()).hexdigest() for passes in (1, 2)}
        if saved.get('input_sha256') not in identities:
            tags.append('<span class="mini-code check">Input updated: reclassify</span>')
        findings = pipeline_diagnostics(case)['findings']
        unknown = [code for code, finding in findings.items() if finding['status'] == 'unknown']
        if unknown:
            tags.append(f'<span class="mini-code check">{h("/".join(unknown))}: insufficient evidence</span>')
    return ''.join(tags)


def gold_tags(entry):
    summary = gold_vote_summary(Path(__file__).resolve().parents[2] / 'Annotate_result', entry)
    votes, reviewers, labels = summary['votes'], summary['reviewers'], list(summary['labels'])
    if not labels:
        return '<span class="mini-code gold" title="No majority annotation">Gold pending</span>'
    labels.sort(key=lambda code: (0, int(code[1:])) if code in CODE_TO_NAME else (1, code))
    badges = ''.join(
        f'<span class="mini-code gold" title="{h("Gold · " + CODE_TO_NAME.get(code, code) + " · " + str(votes[code]) + "/" + str(len(reviewers)) + " annotators")}">{h(code if code in CODE_TO_NAME else code.replace("_", " "))}</span>'
        for code in labels
    )
    if entry.get('gold_note'):
        badges += '<span class="mini-code gold" title="' + h(entry['gold_note']) + '">Variant alignment unverified</span>'
    return badges


def run_metrics(folder):
    """Show saved Gold scores without running a model or recomputing labels."""
    path = folder / 'gold_metrics.json'
    if not path.is_file():
        return ''
    report = read_json(path)
    if 'aligned_available_pairs' in report:
        scores = report['aligned_available_pairs']
        count = report['primary_aligned_available']
        coverage = f'{report["available_pairs"]}/{report["total_selected"]} turns classified'
        scope = 'B0 and Gold unchanged. B2 uses fresh interviews and corpus document evidence.'
        if report.get('status') != 'complete':
            scope += ' Partial results: scores cover completed aligned pairs only.'
    else:
        scores = (report.get('results') or {}).get('aligned_15')
        if not scores:
            return ''
        count = scores['b0']['cases']
        coverage = 'Saved original run'
        scope = 'Scores use the same human majority Gold for both methods.'
    rows = []
    for method in ('b0', 'b2'):
        score = scores[method]
        values = [score.get(name, score.get('micro_' + name, 0.0))
                  for name in ('precision', 'recall', 'f1')]
        rows.append('<tr><th scope="row">' + method.upper() + '</th>'
                    + ''.join(f'<td>{value:.2%}</td>' for value in values) + '</tr>')
    per_label = report.get('per_label_aligned') or {}
    label_rows = []
    for code in ('E4', 'E7', 'E8'):
        item = per_label.get(code)
        if not item:
            continue
        label_rows.append('<tr><th scope="row">' + h(code) + '</th><td>' + h(item['support']) + '</td>'
                          + f'<td>{item["b0"]["f1"]:.2%}</td>'
                          + ''.join(f'<td>{item["b2"][name]:.2%}</td>' for name in ('precision', 'recall', 'f1'))
                          + '</tr>')
    label_table = (details('E4 / E7 / E8 scores',
        '<table><thead><tr><th>Failure</th><th>Gold support</th><th>B0 F1</th>'
        '<th>B2 precision</th><th>B2 recall</th><th>B2 F1</th></tr></thead>'
        '<tbody>' + ''.join(label_rows) + '</tbody></table>') if label_rows else '')
    return ('<section class="run-metrics"><h2>Gold agreement · ' + h(count) + ' aligned turns</h2>'
            + '<p class="note">' + h(coverage) + '. ' + h(scope) + '</p>'
            + '<table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>'
            + '<tbody>' + ''.join(rows) + '</tbody></table>' + label_table
            + '<p class="note">The SelfRAG C01 answer variant is excluded from these aligned scores. '
              'Unresolved Gold-positive labels count as missed labels.</p></section>')


def run_progress(folder):
    path = folder / 'experiment_progress.json'
    if not path.is_file():
        return ''
    progress = read_json(path)
    completion_path = folder / 'completion.json'
    completion = read_json(completion_path) if completion_path.is_file() else {}
    status = completion.get('status', 'running')
    completed = progress.get('completed_turns', 0)
    total = progress.get('total_turns', 16)
    running = progress.get('running_turns', 0)
    errors = progress.get('error_turns', 0)
    return ('<section class="run-progress"><h2>Run status · ' + h(status) + '</h2>'
            + f'<p>{h(completed)}/{h(total)} turns classified · {h(running)} running · '
            + f'{h(errors)} errors · {h(progress.get("workers", 4))} workers</p>'
            + '<p class="note">Reload results to see saved progress. Scores cover completed pairs only until the run finishes.</p></section>')


def run_picker(number, runs, run_key, arm=None):
    if not runs or len(runs) < 2:
        return ''
    options = ''.join(
        f'<option value="{h(key)}"{" selected" if key == run_key else ""}>{h(label)}</option>'
        for key, (label, _) in runs.items())
    condition = f'&arm={arm}' if arm in ('b0', 'b1', 'b2') else ''
    return (f'<label class="run-picker">Question run<select data-case="{number}" '
            f'onchange="location.href=\'/?run=\'+encodeURIComponent(this.value)+\'&case={number}{condition}\'">'
            f'{options}</select></label>')


def paired_report(folder, number, runs, run_key, arm='b2'):
    """Render one condition and case while retaining the complete saved evidence."""
    from .paired_interview import paired_case_page
    return paired_case_page(folder, number, runs, run_key, arm)


def case_page(folder, number, runs=None, run_key=None, arm='b2'):
    manifest = read_json(folder / 'selection.json')
    selection = manifest['selection']
    if not 1 <= number <= len(selection):
        raise IndexError
    protocol = folder / 'experiment_manifest.json'
    if protocol.is_file() and read_json(protocol).get('arms') == ['b1', 'b2']:
        return paired_report(folder, number, runs, run_key, arm)
    item = selection[number - 1]
    cases = {c['query_id']: c for c in read_json(folder / 'inputs.json')}
    case = cases[item['query_id']]
    reviews = read_json(Path(__file__).with_name('interview_reviews.json'))
    path = folder / 'cases' / f'case_{number:03d}' / 'diagnostic_results.json'
    record = next((r for r in read_json(path) if r['query_id'] == item['query_id']), {}) if path.exists() else {}
    turns = record.get('turns', [])
    pending = record.get('pending_question')
    nav = []
    for i, entry in enumerate(selection, 1):
        name = f'{entry["source_method"]} · {entry["conversation_number"]} · T{entry["original_turn"]}'
        current = ' aria-current="page"' if i == number else ''
        other_path = folder / 'cases' / f'case_{i:03d}' / 'diagnostic_results.json'
        other = next((r for r in read_json(other_path) if r['query_id'] == entry['query_id']), {}) if other_path.exists() else {}
        badges = sidebar_tags(cases[entry['query_id']], other, reviews)
        classifier_badges = classifier_sidebar_tags(folder, i)
        b0_badges = classifier_sidebar_tags(folder, i, 'classification_result_b0.json')
        b0_path = folder / 'cases' / f'case_{i:03d}' / 'classification_result_b0.json'
        b0_label = 'MESEC B0' if b0_path.is_file() and read_json(b0_path).get('engine') == 'mesec' else 'B0'
        nav.append(f'<a href="/?run={h(run_key or "default")}&case={i}"{current}><span class="case-heading"><span class="case-name">{h(name)}</span>'
                   f'<span class="gold-tags"><span class="tag-label">Gold</span>{gold_tags(entry)}</span></span>'
                   + (f'<span class="case-tags"><span class="tag-label">{h(b0_label)}</span>{b0_badges}</span>' if b0_badges else '')
                   + f'<span class="case-tags"><span class="tag-label">B2</span>{classifier_badges}</span>'
                   + (f'<span class="case-tags"><span class="tag-label">Questions</span>{badges}</span>' if badges else '')
                   + '</a>')
    fresh_retrieval = (manifest.get('answer_mode') == 'live_native_rag'
                       or any((turn.get('rag_trace') or {}).get('fresh_retrieval') for turn in turns))
    scope_note = ('Each follow-up runs the selected native RAG backend with fresh retrieval. '
                  'Its passages can differ from those used for the original answer.' if fresh_retrieval else
                  'Each follow-up uses the same passages as the original answer. '
                  'Open a follow-up to see what it tells you about the original failure.')
    comparison = classification_comparison(folder, number, gold_tags(item))
    original = case['original_rag_answer']
    blocks = [f'<section id="q0"><h2>Original exchange</h2>{qa(case["question"], original)}{original_trace(case)}</section>']
    if comparison:
        blocks.insert(0, comparison)
    earlier = [original]
    for i, turn in enumerate(turns, 1):
        blocks.append(probe(i, turn, earlier, case, reviews))
        earlier.append(turn['response'])
    if pending:
        blocks.append(probe(len(earlier), pending, earlier, case, reviews, pending=True))
    ledger_html = ledger_section(folder, number)
    if ledger_html:
        blocks.append(ledger_html)
    state = 'Waiting for the interview'
    if record:
        state = 'Interview complete' if record['status'] == 'complete' else 'Interview in progress'
    reason = record.get('stop_reason') or record.get('termination_reason')
    if record.get('diagnostics_partial'):
        state = 'Partial interview'
    if record.get('status') == 'generation_failed':
        state = 'Question generation failed'
    if reason == 'draft_retries_exhausted':
        reason = 'The planner reached its retry limit for the next question.'
    budget = record.get('max_questions') or manifest.get('max_probes_per_failed_turn', 3)
    if reason == 'question_budget_exhausted':
        reason = f'The interview reached its {budget}-question limit. Further uncertainties may remain.'
    if state == 'Interview complete' and not reason:
        reason = (f'The interview reached its {budget}-question limit.' if len(turns) >= budget else 'The planner had no further question.')
    end = f'<footer><b>{state} · Follow-ups answered: {len(turns)}</b><p>{h(reason)}</p></footer>'
    title = f'{h(item["source_method"])} · {h(item["conversation_number"])} · Turn {h(item["original_turn"])}'
    links = ' '.join(f'<a href="#q{i}">{("Original" if i == 0 else "Follow-up " + str(i))}</a>'
                     for i in range(len(turns) + 1 + (1 if pending else 0)))
    if ledger_html:
        links += ' <a href="#ledger">3-Stage Ledger</a>'
    if comparison:
        links = '<a href="#classification">Gold / B0 / B2</a> ' + links
    run_select = run_picker(number, runs, run_key)
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{title} | B2 interviews</title><link rel="stylesheet" href="/style.css">'
            f'<aside><strong>B2 interviews</strong>{run_select}<nav aria-label="Choose an interview">{"".join(nav)}</nav></aside>'
            f'<main><header><h1>{title}</h1><a href="/?run={h(run_key or "default")}&case={number}">Reload results</a></header>'
            f'<p class="note">{h(scope_note)}</p>' + run_progress(folder) + run_metrics(folder)
            + f'<div class="jump">{links}</div>{"".join(blocks)}{end}</main></html>')


class InterviewHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, folder, runs=None, runs_dir=None, **kwargs):
        self.folder = folder
        self.runs = runs or {}
        self.runs_dir = runs_dir
        super().__init__(*args, **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/style.css':
            body = Path(__file__).with_name('interview.css').read_bytes()
            mime = 'text/css'
        elif url.path == '/':
            try:
                runs = dict(self.runs)
                if self.runs_dir is not None:
                    runs.update({key: value for key, value in discover_runs(self.runs_dir).items()
                                 if value[1] != self.folder})
                number = int(parse_qs(url.query).get('case', ['1'])[0])
                query = parse_qs(url.query)
                key = query.get('run', ['default'])[0]
                folder = runs.get(key, ('', self.folder))[1]
                arm = query.get('arm', ['b2'])[0]
                body = case_page(folder, number, runs, key, arm).encode('utf-8')
            except (ValueError, IndexError) as exc:
                if isinstance(exc, json.JSONDecodeError):
                    return self.send_error(503, 'Checkpoint is being updated. Please reload.')
                return self.send_error(404, 'Unknown case')
            except (FileNotFoundError, StopIteration):
                return self.send_error(503, 'Pilot inputs are unavailable.')
            mime = 'text/html'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def discover_runs(folder):
    folders = [folder]
    if folder.name == 'question_generation' and folder.parent.name in ('result', 'outputs'):
        other = 'outputs' if folder.parent.name == 'result' else 'result'
        folders.insert(0, folder.parent.parent / other / 'question_generation')
    runs = {}
    # The explicitly requested directory wins when both contain the same run.
    for base in folders:
        for path in sorted(base.glob('*')):
            if (path.name.startswith(('b2_followup_', 'native16', 'native100')) and path.is_dir()
                    and (path / 'inputs.json').is_file() and (path / 'selection.json').is_file()):
                runs[path.name] = (
                    ('MESEC · ' if path.name.startswith('native16_mesec_') else '')
                    + path.name.replace('b2_followup_', '').replace('_', ' '), path.resolve())
    return dict(sorted(runs.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--runs-dir', type=Path, default=Path('outputs/question_generation'))
    parser.add_argument('--port', type=int, default=8773)
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args()
    for name in ('inputs.json', 'selection.json'):
        if not (args.output_dir / name).is_file():
            parser.error(f'Missing {args.output_dir / name}')
    runs = {'default': (args.output_dir.name, args.output_dir.resolve())}
    runs.update({key: value for key, value in discover_runs(args.runs_dir).items()
                 if value[1] != args.output_dir.resolve()})
    handler = partial(InterviewHandler, folder=args.output_dir.resolve(), runs=runs,
                      runs_dir=args.runs_dir.resolve())
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        print(f'B2 interviews at http://127.0.0.1:{server.server_port}', flush=True)
        print(f'Results folder: {args.output_dir.resolve()}', flush=True)
        if args.open_browser:
            import webbrowser
            webbrowser.open(f'http://127.0.0.1:{server.server_port}/?case=1')
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nInterview server stopped.', flush=True)


if __name__ == '__main__':
    main()
