"""Additional opt-in MTRAG admission requirements; existing definitions stay unchanged."""
POLICY = 'mtrag_reliability_v5_claim_types_verified_exposure'


def add_omission_contract(omission):
    omission['properties'].update(
        essentiality={'type': 'string', 'enum': ['explicit_request', 'necessary_to_answer', 'optional_background', 'uncertain']},
        essential_reason={'type': 'string'}, request_quote={'type': 'string'},
        request_message_index={'type': ['integer', 'null'], 'minimum': 0})
    omission['required'] = list(omission['properties'])


OMISSION_INSTRUCTIONS = (
    'E12 requires a validated correctly answered part of the actual request. For each separate omission '
    'return essentiality=explicit_request|necessary_to_answer|optional_background|uncertain, essential_reason, '
    'request_quote (exact user request text), and request_message_index (null for the current question). '
    'A reference detail alone does not make an aspect essential. Optional or uncertain aspects cannot establish E12. '
)


def omission_errors(item, case, assessments):
    errors = []
    if not any(a.get('relation') == 'supported' and a.get('fact_ids') and not a.get('validation_errors')
               and a.get('question_relation') == 'answers_request' for a in assessments):
        errors.append('E12 requires a validated correctly answered part of the requested need')
    if item.get('essentiality') not in ('explicit_request', 'necessary_to_answer'):
        errors.append('E12 requires an essential requested aspect, not optional or uncertain background')
    if not isinstance(item.get('essential_reason'), str) or not item['essential_reason'].strip():
        errors.append('Explain why the omitted detail is essential to this request')
    quote, index = item.get('request_quote'), item.get('request_message_index')
    text = case.get('original_question', '')
    if index is not None:
        history = case.get('conversation_history') or []
        if type(index) is not int or not 0 <= index < len(history) or history[index]['role'] != 'user':
            errors.append('The request anchor must identify the current question or a preceding user instruction')
            text = ''
        else:
            text = history[index]['content']
    if not isinstance(quote, str) or not quote.strip() or quote not in text:
        errors.append('E12 needs an exact user-request anchor; gold/reference detail alone is not a request')
    return errors
