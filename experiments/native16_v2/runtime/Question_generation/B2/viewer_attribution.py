"""Explain saved attribution decisions without rejudging or changing their labels."""
from html import escape


def h(value):
    return escape(str(value if value is not None else ''), quote=True)


def short(value, limit=48):
    words = str(value or '').split()
    return ' '.join(words[:limit]) + (' …' if len(words) > limit else '')


def status_reason(final):
    status = final.get('attribution_status')
    if status == 'partially_established':
        return ('Some labels passed the evidence checks, but no main cause was accepted.' if not final.get('primary_failure')
                else 'A main cause was accepted, but other attribution checks remain unresolved or rejected.')
    return {
        'established': 'The classifier accepted supported labels and a main cause under its evidence checks.',
        'insufficient_evidence': 'The saved evidence was insufficient to establish an attribution.',
        'needs_review': 'The attribution still needs review; the available checks did not establish a complete result.',
        'no_failure': 'The classifier reported no failure under the supplied evidence and rules.',
    }.get(status, 'Final attribution has not been recorded yet.')


def _probe_spans(probe):
    if str(probe.get('evidence_scope', '')).startswith('type_') and probe.get('execution') != 'original_saved_records':
        return  # Later type checks are not shared original-generator evidence.
    trace = probe.get('rag_trace') or {}
    records = {str(p.get('chunk_id')): p for p in trace.get('scoped_records') or []}
    citations = list(trace.get('answer_evidence') or []) + list((probe.get('evidence_verification') or {}).get('evidence') or [])
    for cite in citations:
        item = records.get(str(cite.get('chunk_id')))
        if item:
            source = {'original_answer': 'original_rag_answer', 'original_question': 'original_question',
                      'selected_context': 'generation_context'}.get(item.get('source'))
            if not source:
                continue  # History may differ from actual generation history; do not conflate them.
            item_id = str(item.get('original_chunk_id')) if source == 'generation_context' else None
        elif not probe.get('evidence_scope'):
            source, item_id = 'generation_context', str(cite.get('chunk_id'))
        else:
            continue
        yield source, item_id, cite.get('quote')


def related_probes(case, code):
    """Match explicit citations or shared exact original spans, never infer causal use."""
    final = case.get('final_attribution') or {}
    citations = (final.get('label_evidence') or {}).get(code) or (
        final.get('label_assessments', {}).get(code, {}).get('evidence') or [])
    matches = []
    for i, probe in enumerate(case.get('turns', []), 1):
        coverage = (case.get('failure_type_coverage') or {}).get(code) or {}
        if (f'probe_{i}' in (coverage.get('probe_ids') or [coverage.get('probe_id')])
                and code in (probe.get('check_codes') or [probe.get('check_code')])
                and coverage.get('result') == 'supported'):
            matches.append((i, 'type-specific evidence review'))
            continue
        explicit = any(c.get('source') == 'probe_observations' and str(c.get('item_id')) == f'probe_{i}' for c in citations)
        shared = False
        for c in citations:
            for source, item_id, quote in _probe_spans(probe):
                cited_id = str(c.get('item_id')) if c.get('item_id') is not None else None
                original = c.get('quote')
                if (c.get('source') == source and cited_id == item_id
                        and isinstance(quote, str) and isinstance(original, str)
                        and min(len(quote.strip()), len(original.strip())) >= 16
                        and (quote in original or original in quote)):
                    shared = True
        if explicit or shared:
            matches.append((i, 'cited probe' if explicit else 'shared original evidence'))
    return matches


def render_explanation(case, result_key):
    final = case.get('final_attribution') or {}
    if not final:
        return ''
    primary = final.get('primary_assessment') or {}
    explanation = ('<div class="attribution-why"><h3>Why this attribution?</h3><p>' + h(status_reason(final)) + '</p>')
    if primary.get('reason'):
        explanation += '<p class="decision-reason"><b>Main-cause reasoning:</b> ' + h(short(primary['reason'])) + '</p>'
        if short(primary['reason']) != primary['reason']:
            explanation += '<details><summary>Full main-cause reasoning</summary><div class="detail-content">' + h(primary['reason']) + '</div></details>'
    for code in final.get('supported_failures') or []:
        assessment = (final.get('label_assessments') or {}).get(code) or {}
        points = assessment.get('key_points') or (final.get('key_points') or {}).get(code) or []
        reason = assessment.get('reason')
        if code == 'E9':
            e9 = final.get('e9_assessment') or {}
            points = [r.get('reason') for r in e9.get('affected_requirements') or [] if r.get('reason')] or points
            reason = reason or e9.get('reason')
        title = code + ' · ' + (final.get('label_names') or {}).get(code, 'Supported label')
        explanation += '<section class="label-explanation"><h4>' + h(title) + '</h4>'
        text = reason or (points[0] if points else 'The recorded classifier accepted this label; inspect its evidence below.')
        explanation += '<p>' + h(short(text)) + '</p>'
        if len(points) > 1:
            explanation += '<p>' + h(short(points[1], 32)) + '</p>'
        matches = related_probes(case, code)
        if matches:
            explanation += '<div class="related-probes"><b>Related questions:</b> '
            explanation += ' '.join(f'<a data-probe-link href="#{h(result_key)}-probe-{i}">Q{i} · {h(kind)}</a>' for i, kind in matches)
            explanation += '</div>'
        else:
            explanation += '<p class="trace-note">No explicit probe citation or matching original evidence span was recorded for this label.</p>'
        evidence = (final.get('label_evidence') or {}).get(code) or assessment.get('evidence') or []
        sources = {'original_rag_answer': 'RAG answer', 'generation_context': 'Selected passage',
                   'generation_history': 'Original generation history', 'source_documents': 'Gold reference',
                   'retrieved_candidates': 'Original retrieval', 'probe_observations': 'Diagnostic probe'}
        if evidence:
            explanation += '<details><summary>Original evidence for ' + h(code) + '</summary><div class="detail-content">'
            for cite in evidence:
                explanation += '<div class="evidence-source">' + h(sources.get(cite.get('source'), cite.get('source')))
                if cite.get('item_id') is not None:
                    explanation += ' · ' + h(cite['item_id'])
                explanation += '</div>'
                if cite.get('quote'):
                    explanation += '<blockquote>' + h(cite['quote']) + '</blockquote>'
                if cite.get('observation'):
                    explanation += '<p>' + h(cite['observation']) + '</p>'
            explanation += '</div></details>'
        explanation += '</section>'
    explanation += '<details><summary>What did the generated questions find?</summary><div class="detail-content">'
    for i, probe in enumerate(case.get('turns', []), 1):
        verification = probe.get('evidence_verification') or {}
        explanation += (f'<p><a data-probe-link href="#{h(result_key)}-probe-{i}"><b>Q{i}</b></a> '
                        + h(short(probe.get('question'), 32)) + '<br><b>Answer review: '
                        + h(verification.get('status', 'not recorded')) + '.</b> '
                        + h(short(verification.get('reason', 'No independent answer review recorded.'), 40)) + '</p>')
    explanation += '</div></details>'
    missing = final.get('missing_evidence') or []
    if missing:
        explanation += '<p class="trace-note"><b>Missing evidence:</b> ' + h('; '.join(str(v) for v in missing)) + '</p>'
    explanation += ('<p class="trace-note">These explanations use saved classifier reasons and probe reviews. '
                    '“Shared original evidence” links matching quotes; it does not prove that a question caused '
                    'the label or improved accuracy. An answer-review status of “supported” refers to the diagnostic conclusion.</p></div>')
    explanation += ('<details><summary>What do the attribution fields mean?</summary><div class="detail-content">'
                    '<p><b>Run status:</b> whether the program finished processing this turn.</p>'
                    '<p><b>Classifier status:</b> whether its attribution is established, partial, or still uncertain.</p>'
                    '<p><b>Primary failure:</b> the accepted main cause of the original failed answer; Unresolved means no main cause was established.</p>'
                    '<p><b>Supported labels:</b> observed defects accepted under the classifier’s record checks. These are model judgments, not human ground truth.</p>'
                    '</div></details>')
    return explanation
