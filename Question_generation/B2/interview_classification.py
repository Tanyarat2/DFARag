"""Render saved B0/B2 results without running or changing a classifier."""
from html import escape
import json

from failure_classification.errorclassification.taxonomy.labels import CODE_TO_NAME, CODE_TO_STAGE
from .mesec_adapter import predicted_labels


def classification_comparison(folder, number, gold_html=''):
    cards = []
    found = False
    for condition, filename, scope in (
            ('B0', 'classification_result_b0.json', 'Original evidence only'),
            ('B2', 'classification_result.json', 'Original evidence plus saved follow-up observations')):
        path = folder / 'cases' / f'case_{number:03d}' / filename
        if not path.is_file():
            cards.append(f'<div><h3>{condition}</h3><p>Not classified yet.</p></div>')
            continue
        found = True
        saved = json.loads(path.read_text(encoding='utf-8'))
        prediction = saved['prediction']
        codes = sorted(predicted_labels(prediction), key=lambda code: int(code[1:]))
        badges = ' '.join(
            '<span class="code">' + escape(CODE_TO_STAGE[code] + ' · ' + code + ' ' + CODE_TO_NAME[code]) + '</span>'
            for code in codes if code in CODE_TO_NAME)
        primary = prediction.get('primary_failure') or prediction.get('primary_failure_type')
        status = prediction.get('attribution_status') or prediction.get('verification_status') or 'needs_review'
        points = prediction.get('key_points') or []
        if not isinstance(points, list):
            points = [points]
        notes = ''.join('<li>' + escape(item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)) + '</li>'
                        for item in points)
        full = escape(json.dumps(prediction, ensure_ascii=False, indent=2))
        cards.append(f'<div><h3>{condition}</h3><p class="note">{escape(scope)}</p>'
                     + '<p>' + (badges or 'No supported failure label') + '</p>'
                     + '<p><b>Primary:</b> ' + escape(str(primary or 'No primary failure attributed')) + '</p>'
                     + '<p><b>Status:</b> ' + escape(status) + '</p>'
                     + '<p class="note">Model: ' + escape(str(saved.get('model') or 'Unspecified')) + '</p>'
                     + '<ul>' + notes + '</ul><details><summary>Full classification and evidence</summary>'
                     + '<pre style="white-space:pre-wrap;max-height:34rem;overflow:auto">' + full + '</pre></details></div>')
    if not found:
        return ''
    return ('<section id="classification"><h2>Gold / B0 / B2 comparison</h2>'
            + '<p><b>Gold · human majority:</b> ' + gold_html + '</p>'
            + '<p class="note">Gold labels are read from the repository annotations for this method, conversation and turn. '
            'They are shown for comparison and are not added to the classifier inputs.</p>'
            + '<div class="qa">' + ''.join(cards) + '</div></section>')
