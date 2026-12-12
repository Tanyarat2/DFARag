"""Condition-blind semantic attribution with one shared bounded review."""
from common import digest, read, write
from contracts import catalog, validate_prediction
from interview import compact_observations
from prompts import attribution_prompt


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
    identity = digest([packet, definitions, 'semantic_attribution_v3'])
    if path.exists():
        saved = read(path)
        if saved['classification_input_sha256'] != identity:
            raise ValueError('Classification fingerprint changed')
        validate_prediction(saved['prediction'], case, intent, record['turns'])
        return saved
    validate = lambda value: validate_prediction(value, case, intent, record['turns'])
    first = model.ask('classification', 'semantic_initial', attribution_prompt(packet, definitions),
                      validate, tokens=9500, repairs=1)
    reviewed = model.ask('classification', 'semantic_independent_review',
        attribution_prompt(packet, definitions, review=first), validate, tokens=9500, repairs=1)
    result = {'engine': 'failure_classification', 'case_id': case['case_id'],
        'classification_input_sha256': identity, 'model': model.runner.model,
        'policy': 'semantic_requirement_attribution_v3', 'prediction': reviewed,
        'audit': {'initial': first, 'reviewed': reviewed, 'condition_blind': True},
        'api_calls': model.runner.api_calls, 'cache_hits': model.runner.cache_hits,
        'usage': model.runner.usage}
    write(path.with_name('classification_input.json'), packet)
    write(path, result)
    return result
