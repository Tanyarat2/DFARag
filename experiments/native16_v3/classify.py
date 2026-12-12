"""Condition-blind semantic attribution with one shared bounded review."""
from common import digest, read, write
from contracts import catalog, validate_prediction
from interview import compact_observations
from prompts import attribution_prompt


CLASSIFICATION_POLICY = 'semantic_attribution_v3_evidence_repair_v2'


def validate_classifier_response(value, case, intent, probes):
    """Send invalid supported proposals through the bounded correction loop."""
    normalized = validate_prediction(value, case, intent, probes)
    issues = [check['code'] + ': ' + check['prerequisite_error']
              + ('; ' + '; '.join(item['reason'] for item in check.get('rejected_citations', []))
                 if check.get('rejected_citations') else '')
              for check in normalized['checks']
              if check.get('model_proposed_status') == 'supported' and check.get('prerequisite_error')]
    if issues:
        raise ValueError('Supported proposals failed evidence validation: ' + ' | '.join(issues)
                         + '. Re-read the actual ORIGINAL source text. Correct the evidence and mechanism, '
                         'or return unknown/not_supported when the prerequisite cannot be met. '
                         'Do not invent quotes or force a failure label. Omit prior validation metadata.')
    return normalized


def classifier_packet(case, intent, record, replay):
    return {'question': case['original_question'], 'original_answer': case['original_rag_answer'],
        'intent': intent, 'source_catalog': catalog(case, references=True),
        'trace_status': case.get('trace_status', {}),
        'pipeline_metadata': case.get('pipeline_metadata', {}),
        'original_reranking_trace': case.get('original_reranking_trace'),
        'probe_observations': compact_observations(record['turns']),
        'controlled_replay': replay}


def classify(case, intent, record, replay, model, definitions, path):
    packet = classifier_packet(case, intent, record, replay)
    identity = digest([packet, definitions, CLASSIFICATION_POLICY])
    if path.exists():
        saved = read(path)
        if saved['classification_input_sha256'] != identity:
            raise ValueError('Classification fingerprint changed')
        validate_classifier_response(saved['prediction'], case, intent, record['turns'])
        return saved
    validate = lambda value: validate_classifier_response(value, case, intent, record['turns'])
    first = model.ask('classification', CLASSIFICATION_POLICY + '_initial', attribution_prompt(packet, definitions),
                      validate, tokens=9500, repairs=1)
    reviewed = model.ask('classification', CLASSIFICATION_POLICY + '_independent_review',
        attribution_prompt(packet, definitions, review=first), validate, tokens=9500, repairs=1)
    result = {'engine': 'failure_classification', 'case_id': case['case_id'],
        'classification_input_sha256': identity, 'model': model.runner.model,
        'policy': 'semantic_requirement_attribution_v3', 'prediction': reviewed,
        'audit': {'initial': first, 'reviewed': reviewed, 'condition_blind': True,
                  'response_validation_policy': CLASSIFICATION_POLICY},
        'api_calls': model.runner.api_calls, 'cache_hits': model.runner.cache_hits,
        'usage': model.runner.usage}
    write(path.with_name('classification_input.json'), packet)
    write(path, result)
    return result
