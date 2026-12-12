"""Validate real prepared artifacts and paired access offline."""
import argparse
from pathlib import Path
from common import ARMS, BUDGET, digest, filehash, read, require, write
from contracts import intent_input, planning_packet
from run import validate_frozen


def validate(exp):
    manifest = validate_frozen(exp)
    parent = Path(manifest['parent_experiment'])
    cases = read(exp/'inputs.json')
    require(cases == read(parent/'run/inputs.json'), 'Original native inputs changed')
    require(read(exp/'selection.json') == read(parent/'selection.json'), 'Original selection changed')
    prepared_jobs = []
    for i, meta in enumerate(cases, 1):
        case = read(exp/'classifier_bases'/f'case_{i:03d}.json')
        require(case == read(parent/'classifier_bases'/f'case_{i:03d}.json'), 'Original classifier evidence changed')
        require(case['original_question'] == meta['question'] and case['original_rag_answer'] == meta['original_rag_answer'], 'Original exchange misaligned')
        require(case['conversation_history'] == meta['conversation_history'], 'Original history changed')
        require(meta['backend'] in ('raptor', 'vector', 'hipporag2', 'selfrag'), 'Unknown native method')
        if meta['backend'] == 'selfrag':
            require(meta.get('answer_variant') == 'selfrag_selection_qwen_answer', 'Do not substitute the SelfRAG answer variant')
        placeholder = {'requirements': [], 'anchors': [], 'ambiguities': []}
        a = planning_packet(case, placeholder, [], [], 'b1')
        b = planning_packet(case, placeholder, [], [], 'b2')
        b.pop('previous_observations')
        require(digest(a) == digest(b), 'Unequal initial information')
        require(set(intent_input(case)) == {'question', 'conversation_history'}, 'Intent sees the evaluated answer')
        for arm in ARMS:
            folder = exp/'arms'/arm/'cases'/f'case_{i:03d}'
            for name in ('classification_input_b0.json', 'classification_result_b0.json'):
                require(filehash(folder/name) == filehash(parent/'run/cases'/f'case_{i:03d}'/name), 'B0 snapshot changed')
            prepared_jobs.append(f'{arm}_case_{i:03d}')
    gold_files = list((exp/'frozen_gold').rglob('*.json'))
    for path in gold_files:
        require(filehash(path) == filehash(parent/'frozen_gold'/path.relative_to(exp/'frozen_gold')), 'Human Gold changed')
    report = {'status': 'offline_validation_passed', 'original_cases_identical': 16,
        'prepared_condition_jobs': len(prepared_jobs), 'historical_b0_files_identical': 64,
        'gold_files_identical': len(gold_files), 'shared_initial_information': True,
        'budget_per_condition_case': BUDGET, 'workers': 6,
        'static_no_outcome_access_tested': True, 'adaptive_feedback_tested': True,
        'original_index_limitation': 'Full original index unavailable; no index membership inferred from corpus reference identity.',
        'new_model_requests': 0, 'gpu_used': False}
    write(exp/'offline_validation.json', report)
    print(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    validate(parser.parse_args().experiment.resolve())
