"""Reclassify saved V3 packets locally; no native RAG/GPU or human Gold inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import digest, filehash, read, write
from contracts import catalog
from classify import CLASSIFICATION_POLICY, validate_classifier_response
from prompts import attribution_prompt
from interview import validate_completed


def restore_case(packet, case_id):
    """Restore validation fields and require an identical original source catalog."""
    case = {'case_id': case_id, 'original_question': packet['question'],
            'original_rag_answer': packet['original_answer'],
            'pipeline_metadata': packet.get('pipeline_metadata', {}),
            'trace_status': packet.get('trace_status', {}),
            'original_reranking_trace': packet.get('original_reranking_trace')}
    sources = packet['source_catalog']
    for field, prefix in (('conversation_history', 'history'), ('generation_history', 'genhistory'),
                          ('generation_context', 'context'), ('retrieved_candidates', 'retrieved'),
                          ('indexed_chunks', 'indexed'), ('source_documents', 'document'),
                          ('reference_passages', 'reference')):
        entries = [(int(ref[len(prefix)+1:]), source) for ref, source in sources.items()
                   if ref.startswith(prefix + '_') and ref[len(prefix)+1:].isdigit()]
        if not entries:
            case[field] = None if field in ('indexed_chunks', 'source_documents') else []
            continue
        items = [{'text': ''} for _ in range(max(index for index, _ in entries))]
        for index, source in entries:
            items[index-1] = {'text': source['text'], 'chunk_id': source['item_id'], 'role': source['role']}
        case[field] = items
    if catalog(case, references=True) != sources:
        raise ValueError('Original source catalog cannot be reproduced exactly; refusing reclassification')
    return case


def reclassify(snapshot, output, arms=('b1', 'b2'), cases=None, execute=False):
    snapshot, output = snapshot.resolve(), output.resolve()
    if snapshot == output or snapshot in output.parents or output in snapshot.parents:
        raise ValueError('Use a separate output directory; original snapshots must remain unchanged')
    manifest = read(snapshot/'experiment_manifest.json')
    definitions = read(snapshot/'semantic_taxonomy.json')
    selection = read(snapshot/'selection.json')['selection']
    jobs, unavailable = [], []
    for arm in arms:
        for number, meta in enumerate(selection, 1):
            if cases and number not in cases:
                continue
            source = snapshot/'arms'/arm/'cases'/f'case_{number:03d}'
            if not (source/'classification_input.json').is_file():
                unavailable.append({'arm': arm, 'case': number, 'reason': 'No saved classifier input; native interview must finish first'})
                continue
            packet = read(source/'classification_input.json')
            case = restore_case(packet, meta['query_id'])
            records = read(source/'diagnostic_results.json')
            if len(records) != 1 or records[0]['query_id'] != meta['query_id'] or not records[0].get('turns'):
                raise ValueError('Missing or mismatched native interview: '+str(source))
            validate_completed(records[0])
            jobs.append((arm, number, source, packet, case))
    preflight = {'source_snapshot': str(snapshot), 'policy': CLASSIFICATION_POLICY,
                 'model': manifest['model'], 'eligible_jobs': len(jobs), 'unavailable_jobs': unavailable,
                 'gpu_required': False, 'new_native_probes': 0, 'human_gold_used': False,
                 'max_classification_requests_per_job': 4}
    write(output/'preflight.json', preflight)
    print('PREFLIGHT:', len(jobs), 'saved jobs;', len(unavailable), 'need native execution; no GPU.', flush=True)
    if not execute:
        return preflight
    # Import the provider client only for actual inference. Credentials stay in the environment.
    import os
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise RuntimeError('OPENROUTER_API_KEY is not configured; no model requests were made')
    from failure_classification.errorclassification.api.client import ClassifierRunner
    from api import Model

    class Runner(ClassifierRunner):
        def build_chat_completion_arguments(self, *args, **kwargs):
            result = super().build_chat_completion_arguments(*args, **kwargs)
            result['reasoning_effort'] = 'low'
            return result

    failures = []
    for arm, number, source, packet, case in jobs:
        folder = output/'arms'/arm/'cases'/f'case_{number:03d}'
        path = folder/'classification_result.json'
        identity = digest([packet, definitions, CLASSIFICATION_POLICY])
        validate = lambda value: validate_classifier_response(value, case, packet['intent'], packet['probe_observations'])
        if path.is_file():
            existing = read(path)
            if existing['classification_input_sha256'] != identity:
                raise ValueError('Review fingerprint changed; choose a new output directory')
            validate(existing['prediction'])
            continue
        runner = Runner(manifest['model'], {}, {}, api_base_url='https://openrouter.ai/api/v1',
                        api_key_env='OPENROUTER_API_KEY', cache_namespace='v3_review_'+identity[:24],
                        cache_path=output/'.request_cache'/f'{identity}.json')
        model = Model(runner, folder/'.model')
        try:
            first = model.ask('classification', CLASSIFICATION_POLICY+'_initial',
                              attribution_prompt(packet, definitions), validate, tokens=9500, repairs=1)
            reviewed = model.ask('classification', CLASSIFICATION_POLICY+'_independent_review',
                                 attribution_prompt(packet, definitions, review=first), validate, tokens=9500, repairs=1)
            write(folder/'classification_input.json', packet)
            write(path, {'engine': 'failure_classification', 'case_id': case['case_id'],
                         'classification_input_sha256': identity, 'model': manifest['model'],
                         'policy': 'semantic_requirement_attribution_v3', 'prediction': reviewed,
                         'audit': {'initial': first, 'reviewed': reviewed, 'condition_blind': True,
                                   'response_validation_policy': CLASSIFICATION_POLICY},
                         'source_result_sha256': (filehash(source/'classification_result.json')
                                                  if (source/'classification_result.json').is_file() else None),
                         'api_calls': runner.api_calls, 'cache_hits': runner.cache_hits, 'usage': runner.usage})
            print('RECLASSIFIED', arm.upper(), number, reviewed['supported_failures'], flush=True)
        except Exception as error:
            # Do not persist provider messages that could contain request headers.
            issue = {'arm': arm, 'case': number, 'error_type': type(error).__name__,
                     'evidence_errors': [entry['error'] for entry in model.ledger if entry.get('status') == 'contract_error']}
            failures.append(issue)
            write(folder/'classification_error.json', issue)
            print('REVIEW FAILED', arm.upper(), number, type(error).__name__, flush=True)
            if getattr(error, 'status_code', None) in (400, 401, 402, 403, 404):
                break
        finally:
            runner.client.close()
    completed = sum((output/'arms'/arm/'cases'/f'case_{number:03d}'/'classification_result.json').is_file()
                    for arm, number, *_ in jobs)
    write(output/'completion.json', {**preflight, 'reviewed_jobs': completed,
          'status': 'reviewed_available_interviews' if completed == len(jobs) else 'incomplete',
          'all_native_cases_complete': not unavailable, 'errors': failures})
    if completed != len(jobs):
        raise RuntimeError('Some classifications require review; inspect saved evidence errors')
    return preflight


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--arms', choices=('b1', 'b2'), nargs='+', default=['b1', 'b2'])
    parser.add_argument('--cases', type=int, nargs='+')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    parser.error('This semantic-classifier runner is archived. Use python -m Question_generation.B2.run_mesec_matched [--execute] for matched MESEC B0/B1/B2.')
