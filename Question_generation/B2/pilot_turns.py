"""Frozen development selection. Annotation files are never loaded at inference."""
from pathlib import Path

from .inputs import iter_case_rows
from .observed_attribution import prepare_observed


PILOT_IDS = (
    'Vector:2f484ad8f3baf91136f040855892c82e#2',
    'HippoRag:1dcbbeb35d4d25ba1ffb787a9f2080e2#2',
    'Vector:5b2404d71f9ff7edabddb3b1a8b329e7#4',
    'Raptor:1c74814752c3f9d4ed0b99c16e1ed192#1',
    'Raptor:4a8369b7403e54df94d7fa495a4eff27#5',
    'Raptor:2f94b6fb4c6f941decd0609eb126610b#4',
    'Vector:81afaf82a0d9a5fad6eaa196f8d9641c#8',
    'Vector:766728e82e315ca65d97b6b162faea0c#2',
)


RAG_N_IDS = (
    'HippoRag:1065ea5ad1ae2b90e6fce67d851a7a66#1',
    'HippoRag:1c041ce47a81941c26899fdf08bde961#8',
    'Raptor:1c74814752c3f9d4ed0b99c16e1ed192#1',
    'Raptor:258193fc88e0e73322e288aa03719260#5',
    'SelfRAG:1c041ce47a81941c26899fdf08bde961#1',
    'SelfRAG:f0d30863222ebd30fc68c43ac3ae94bb#8',
    'Vector:1065ea5ad1ae2b90e6fce67d851a7a66#1',
    'Vector:d5b1e735a040853ed361a3dfde1b8ef0#9',
    'HippoRag:0ef145e49938dfb9b6eefe781d21dca8#3',
    'SelfRAG:1c0e5e78f1a16ea2eb2165b6aa31dc61#1',
)


def pilot_ids(folder):
    return RAG_N_IDS if Path(folder).name == 'RAG_N' else PILOT_IDS


def load_pilot(folder, *, version='v1'):
    found = {}
    ids = pilot_ids(folder)
    for method in dict.fromkeys(key.split(':')[0] for key in ids):
        for row in iter_case_rows(Path(folder) / (method + '.jsonl')):
            key = row['case_id']
            if key not in ids:
                continue
            if key in found or row['method'] != method or key != f"{method}:{row['id']}#{row['turn']}":
                raise ValueError('Ambiguous pilot turn: ' + key)
            if ids == RAG_N_IDS and row.get('run') != method + '_N':
                raise ValueError('Incorrect source run for ' + key)
            case = prepare_observed(row)
            if case['stage_audit']['original']['selection'] != 'available':
                raise ValueError('Pilot needs a matched native ranking and generator input: ' + key)
            ranked = case['original_reranking_trace']['reranked_candidates']
            case['pilot_trace'] = {
                'policy': 'selected_first_v1',
                'executed_query': case.get('recorded_retrieval_query'),
                'retrieved_candidates': case['original_retrieved_candidates'],
                'reranked_ids': [p.get('chunk_id') or p['id'] for p in sorted(ranked, key=lambda p: p['rerank_rank'])],
                'selected_ids': [p['chunk_id'] for p in case['generation_context']],
            }
            if version in {'v2', 'v3'}:
                case['pilot_trace'].update(
                    interview_version=version, record_question_source=True,
                    trace_status=case['trace_status'])
            found[key] = ({k: case[k] for k in ('query_id', 'question', 'original_rag_answer',
                            'conversation_history', 'generation_context', 'pilot_trace')},
                          {k: case[k] for k in ('query_id', 'conversation_id', 'original_turn',
                                                'source_method', 'conversation_number')})
            if ids == RAG_N_IDS:
                found[key][1]['source_run'] = row['run']
                found[key][1]['domain'] = row['domain']
    missing = set(ids) - found.keys()
    if missing:
        raise ValueError(f'Missing pilot cases: {sorted(missing)}')
    cases, selection = zip(*(found[key] for key in ids))
    return list(cases), list(selection)


def classifier_evidence(case, source, record, *, ledger=None):
    """Keep later replies distinct from the original retrieval and generation."""
    trace = case['pilot_trace']
    turns = record['turns']
    probe_observations = []
    for i, t in enumerate(turns, 1):
        if 'evidence_verification' not in t:
            continue
        obs = {
            'probe_id': f'probe_{i}', 'question': t['question'], 'answer': t['response'],
            'evidence': t['rag_trace']['answer_evidence'], 'abstained': t['rag_trace']['abstained'],
            'verification': t['evidence_verification'],
            'fresh_retrieval': bool((t.get('rag_trace') or {}).get('fresh_retrieval')),
            'frozen_result': t['rag_trace'].get('frozen_result'),
            'frozen_verification': t['rag_trace'].get('frozen_verification'),
            'retrieval_decision': t['rag_trace'].get('retrieval_decision'),
        }
        plan = (t.get('question_source') or {}).get('diagnostic_plan')
        if plan is not None:
            obs['diagnostic_plan'] = plan
        probe_observations.append(obs)
    pack = {
        'case_id': case['query_id'], 'original_question': case['question'],
        'original_rag_answer': case['original_rag_answer'],
        'conversation_history': case['conversation_history'],
        'retrieved_candidates': trace['retrieved_candidates'],
        'generation_context': case['generation_context'],
        'trace_status': trace.get('trace_status', {}),
        'pipeline_metadata': {'method': source['source_method'], 'turn': source['original_turn'],
                              'original_retrieval_query': trace['executed_query'],
                              'original_reranked_ids': trace['reranked_ids'],
                              'original_selected_ids': trace['selected_ids'],
                              'probe_mode': source.get('answer_mode', 'frozen original generator context')},
        'subquestions': [t['question'] for t in turns],
        'probe_observations': probe_observations,
    }
    if ledger is not None:
        pack['diagnostic_evidence_ledger'] = ledger
    return pack


def classifier_references(folder):
    """Load evaluator document identities separately from the interview inputs."""
    from .evidence_inputs import passages
    references = {}
    ids = pilot_ids(folder)
    for method in dict.fromkeys(key.split(':')[0] for key in ids):
        for row in iter_case_rows(Path(folder) / (method + '.jsonl')):
            if row['case_id'] in ids:
                docs = (passages(row.get('gold_documents'), 'gold_documents')
                        if (row.get('gold_support') or {}).get('status') in (None, 'available') else None)
                references[row['case_id']] = {
                    'reference_passages': docs,
                    'gold_source_documents': [
                        {'doc_id': p['doc_id'], 'text': p['text']} for p in docs or [] if p.get('doc_id')
                    ] or None,
                    'original_reranking_trace': row.get('original_reranking_trace'),
                    'retrieved_candidates': passages(row.get('original_retrieved_candidates'), 'original_retrieved_candidates'),
                }
    return references


def export_classifier_case(output, case, source, record, references, *, ledger=None):
    """Run upstream document checks for every case, including zero-probe cases."""
    from .json_io import write_json as _write_json
    from failure_classification.errorclassification.evidence.assessment import pipeline_diagnostics
    pack = classifier_evidence(case, source, record, ledger=ledger)
    pack.update(references)
    pack['document_mapping_status'] = (
        'explicit reference document IDs available' if pack['gold_source_documents']
        else 'unknown: reference passage IDs have no verified parent document IDs')
    pack['classification_policy'] = (
        'Review original retrieval and reranking independently of probe correctness, '
        'abstention, stopping or generation findings. Missing document identities '
        'leave E4/E7/E8 unknown. Review E5/E6 semantically against the original request.')
    diagnostics = pipeline_diagnostics(pack)
    pack['upstream_assessability'] = diagnostics['findings']
    if ledger is not None:
        _write_json(output / 'diagnostic_ledger.json', ledger)
    _write_json(output / 'classification_input.json', pack)
    _write_json(output / 'pipeline_diagnostics.json', diagnostics)
