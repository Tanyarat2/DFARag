"""Display provenance and upstream observations separately from original attribution."""
import html
import json

from .stage_evidence import experiment_findings


def render_stages(case):
    evidence = case.get('evidence_case') or {}
    audit = evidence.get('stage_audit')
    if not audit:
        return ''
    h = lambda value: html.escape(str(value), quote=True)
    original = audit['original']
    body = ('<div class="probe-effect"><div class="effect-heading">Which stages can we inspect?</div>'
            + ''.join('<div class="effect-row"><b>' + h(name) + '</b><p>' + h(original.get(key)) + '</p></div>'
                      for key, name in [('retrieval', 'Original retrieval'), ('selection', 'Original selection'),
                                        ('generation_context', 'Original selected context')])
            + '<p class="effect-note">Missing original logs leave upstream causes unresolved. '
              'Later experiments are shown separately below.</p></div>')
    experiment = evidence.get('saved_experiment') or {}
    if case.get('access_policy') == 'observed_records_only_v1':
        if not experiment.get('available'):
            return body
        return (body + '<div class="probe-effect"><div class="effect-heading">Observed later experiment</div>'
                + '<p>' + h(experiment.get('execution_id')) + '</p><p>'
                + h(f'{len(experiment.get("retrieved", []))} retrieved passages; '
                    f'{len(experiment.get("selected", []))} selected passages.')
                + '</p><p>Recorded list sizes are not relevance scores. Findings apply only to this later execution; '
                  'no original-answer cause is inferred.</p></div>')
    if not experiment.get('available'):
        return body + '<p class="subtle">Saved experiment unavailable: ' + h('; '.join(experiment.get('limitations', []))) + '</p>'
    findings = case.get('saved_experiment_findings') or experiment_findings(evidence, case.get('turns', []))
    metrics = findings['metrics']
    references = len(metrics['reference_ids'])
    count = lambda key: len(metrics.get(key) or [])
    body += ('<div class="probe-effect"><div class="effect-heading">Saved experiment: retrieval &amp; selection</div>'
             '<p class="effect-note"><b>Separate later execution. Original-answer cause is not established.</b></p>'
             '<div class="effect-row"><b>Record provenance</b><p>' + h(experiment['status'].replace('_', ' ')) + '</p></div>')
    if references:
        body += ('<div class="effect-row"><b>Reference passages</b><p>'
                 + h(f'{count("retrieved_reference_ids")}/{references} retrieved; '
                     f'{count("selected_reference_ids")} retained after selection; '
                     f'{count("dropped_reference_ids")} retrieved references dropped.') + '</p></div>'
                 + '<div class="effect-row"><b>Top 3 selected</b><p>'
                 + h(f'{count("top_three_reference_ids")} reference passage(s).') + '</p></div>')
    else:
        body += '<p class="effect-note">No reference passages supplied; reference coverage and loss ratios are undefined.</p>'
    indications = ', '.join(findings.get('threshold_indications') or [])
    if indications:
        body += ('<div class="effect-row"><b>Provisional count signals</b><p>' + h(indications)
                 + ' passage-based indications only. Semantic relevance and document mapping need review.</p></div>')
    body += ('<p class="effect-note">These counts are calculated from saved passage IDs, not from generated Q&amp;A '
             'or human error labels. Inspect the scoped probes for semantic findings.</p>'
             '<details><summary>Experiment passages, provenance &amp; limitations</summary><div class="detail-content">'
             '<p>' + h(' '.join(findings.get('limitations', []))) + '</p>'
             '<pre>' + h(json.dumps({'execution_id': experiment['execution_id'],
                                     'provenance': experiment['provenance'], 'metrics': metrics},
                                    ensure_ascii=False, indent=2)) + '</pre>')
    for key, title in [('retrieved', 'Later experiment retrieved candidates'), ('selected', 'Later experiment selected passages')]:
        body += '<b class="audit-label">' + title + '</b>'
        body += ''.join('<div class="chunk"><small>' + h(p['chunk_id']) + ' · rank ' + h(p['rank'])
                        + '</small><p>' + h(p['text']) + '</p></div>' for p in experiment[key])
    return body + '</div></details></div>'
