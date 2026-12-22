"""Conservative non-factual clarification spans in MTRAG answers.

Only explicit request forms are excluded. Asserted prefixes, explanations,
relative clauses and uncertain mixtures remain available for factual assessment.
"""
import re
import copy

INSTRUCTIONS = ('PURE CLARIFICATION EXCLUSION: excluded_clarifications are requests, not factual '
    'assertions. Do not map, judge, or propose generation defects for those spans or their numbers. '
    'Continue checking every factual assertion outside them, including factual clauses attached to '
    'requests. Each extra E11/E15/E16 finding must include answer_quote naming the exact factual '
    'answer assertion being checked. Clarification alone does not establish a generation defect. '
    'A conditional invitation to provide details followed only by an offer of further help is also '
    'a conversational follow-up, not a factual assertion about the subject. ')


def add_finding_anchor(schema):
    item = schema['schema']['properties']['findings']['items']
    item['properties']['answer_quote'] = {'type': 'string'}
    if 'answer_quote' not in item['required']:
        item['required'].append('answer_quote')

_REQUEST = re.compile(
    r'(?:(?:please\s+)?(?:provide|share|give)(?:\s+(?:me|us))?\s+'
    r'(?:(?:more|some|additional|further)\s+)?(?:context|details|information|clarification)'
    r'|(?:can|could|would)\s+you(?:\s+please)?\s+(?:clarify|specify|elaborate|'
    r'(?:provide|share|give)\s+(?:(?:more|some|additional|further)\s+)?(?:context|details|information))'
    r'|please\s+(?:clarify|specify|elaborate)'
    r'|what\s+do\s+you\s+mean\s+by)\b', re.I)
_CONDITION = re.compile(
    r'^if\s+you\s+(?:need|want|would\s+like)\s+'
    r'(?:(?:specific|more|additional|further)\s+)?(?:guidance|help|information|details|assistance)'
    r'(?:\s+(?:on|about|regarding|with)\s+[^,;.!?]+)?\s*,\s*', re.I)
_ASSERTIVE = re.compile(
    r'\b(?:because|since|given|although|however|but|whereas|therefore|fact\s+that|'
    r'who|which\s+(?:is|are|was|were)|that\s+(?:is|are|was|were)|'
    r'is|are|was|were|has|have|had|must|will|covers|protects|guarantees|ends|qualifies|requires)\b', re.I)
_FOLLOWUP_OFFER = re.compile(
    r'^if\s+you\s+(?:can\s+)?(?:provide|share|give)(?:\s+(?:me|us))?\s+'
    r'(?:(?:more|some|additional|further)\s+)?(?:context|details|information)'
    r'(?P<topic>\s+(?:about|on|regarding)\s+[^,;.!?]+)?\s*,\s*'
    r'i\s+(?:can|could)\s+(?:offer|provide)\s+'
    r'(?:(?:further|more|additional)\s+)?(?:assistance|help|guidance)$', re.I)


def _pure_request(text):
    text = text.strip().rstrip('.!?').strip()
    offer = _FOLLOWUP_OFFER.fullmatch(text)
    if offer:
        # Only an invitation plus a generic help offer. Topic assertions and
        # additional advice cannot be hidden inside this exclusion.
        return not _ASSERTIVE.search(offer.group('topic') or '')
    condition = _CONDITION.match(text)
    if condition:
        # A hypothetical user need is not a factual claim about the topic.
        if _ASSERTIVE.search(condition.group()):
            return False
        text = text[condition.end():]
    request = _REQUEST.match(text)
    if not request:
        return False
    rest = text[request.end():].strip()
    if re.search(r'[:;,]|\b(?:and|but|because|since|given|therefore|although|however)\b', rest, re.I):
        return False
    # Whether/which questions ask for a binding, but an asserted explanation
    # attached to a request must not disappear merely because of that request.
    if re.match(r'^(?:whether|which\b(?!\s+(?:is|are|was|were))|what\s+you\s+mean\b)', rest, re.I):
        return not re.search(r'\b(?:because|since|given|although|however|but|fact\s+that)\b', rest, re.I)
    if _ASSERTIVE.search(rest):
        return False
    return (not rest or bool(re.match(
        r'^(?:what\s+you\s+mean\b|(?:your|the|this|that)\s+(?:question|request|meaning|point|context|situation|issue|term|reference)\b|'
        r'(?:about|on|regarding|for|by|with)\b|["“\']|(?:an?\s+)?\d+(?:-[\w]+)*)', rest, re.I))
        or request.group().lower().startswith('what do you mean by'))


def clarification_spans(answer):
    """Return exact original offsets; do not alter the answer or infer evidence."""
    spans = []
    boundaries = [0] + [m.end() for m in re.finditer(r'(?<=[.!?])\s+|\n+', answer)] + [len(answer)]
    for left, right in zip(boundaries, boundaries[1:]):
        sentence = answer[left:right]
        candidates = [(left, right)]
        # A request attached to a factual clause is excluded independently.
        cuts = [left] + [left + m.end() for m in re.finditer(r'[,;]\s*', sentence)] + [right]
        candidates.extend(zip(cuts, cuts[1:]))
        for start, end in candidates:
            while start < end and answer[start].isspace(): start += 1
            while end > start and (answer[end - 1].isspace() or answer[end - 1] in ',;'): end -= 1
            if start == end or any(a['start'] <= start and end <= a['end'] for a in spans):
                continue
            if _pure_request(answer[start:end]):
                spans.append({'start': start, 'end': end, 'quote': answer[start:end],
                    'reason': 'pure_clarification_request', 'factual_evidence_required': False})
    return sorted(spans, key=lambda span: span['start'])


def wholly_excluded(start, end, spans):
    return any(s['start'] <= start and end <= s['end'] for s in spans)


def excluded_quote(answer, quote, spans):
    if not isinstance(quote, str) or not quote.strip():
        return False
    positions = list(re.finditer(re.escape(quote), answer))
    return bool(positions) and all(wholly_excluded(m.start(), m.end(), spans) for m in positions)


def clarification_only(answer, spans):
    chars = list(answer)
    for span in spans:
        chars[span['start']:span['end']] = ' ' * (span['end'] - span['start'])
    return bool(spans) and not re.search(r'\w', ''.join(chars))


def filter_findings(raw, answer, spans):
    """Exclude only findings anchored entirely to a non-factual request."""
    retained, excluded, errors = [], [], []
    for finding in raw.get('findings', []) if isinstance(raw.get('findings'), list) else []:
        if not isinstance(finding, dict):
            retained.append(finding)
            continue
        quote = finding.get('answer_quote')
        evidence = finding.get('evidence', [])
        answer_quotes = [e.get('quote') for e in evidence if isinstance(e, dict)
                         and e.get('source') == 'original_rag_answer'] if isinstance(evidence, list) else []
        if clarification_only(answer, spans) or excluded_quote(answer, quote, spans) or (
                quote is None and answer_quotes and all(excluded_quote(answer, q, spans) for q in answer_quotes)):
            excluded.append(copy.deepcopy(finding))
        elif quote is not None and (not isinstance(quote, str) or not quote.strip() or quote not in answer):
            errors.append(f"{finding.get('code')}: answer_quote must be an exact factual answer substring")
        else:
            retained.append(finding)
    raw['findings'] = retained
    return errors, excluded
