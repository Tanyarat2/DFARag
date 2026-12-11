"""Refresh reports and metrics from saved V2 outputs; never execute a model."""
import argparse
import importlib.util
import json
from pathlib import Path


def load_driver(experiment):
    spec = importlib.util.spec_from_file_location('native16_saved_driver', experiment / 'run_experiment.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def validate_saved_results(driver):
    driver.validate_frozen()
    completed = 0
    for i, meta in enumerate(driver.CASES, 1):
        folder = driver.RUN / 'cases' / f'case_{i:03d}'
        path = folder / 'classification_result.json'
        if not path.is_file():
            continue
        if not driver.pilot.case_done(folder):
            raise ValueError(f'Classification without completed reviewed Q&A: case {i}')
        case = driver.read(folder / 'classification_input.json')
        result = driver.read(path)
        expected = driver.digest([driver.MANIFEST['experiment_id'], case,
                                  driver.MANIFEST['classifier_model'], driver.SETTINGS])
        if result.get('input_sha256') != expected or case['case_id'] != result.get('case_id'):
            raise ValueError(f'Saved classification fingerprint mismatch: case {i}')
        if case['original_question'] != meta['question'] or case['original_rag_answer'] != meta['original_rag_answer']:
            raise ValueError(f'Original exchange mismatch: case {i}')
        record, = driver.read(folder / 'diagnostic_results.json')
        if case['subquestions'] != [turn['question'] for turn in record['turns']]:
            raise ValueError(f'Classification does not match saved questions: case {i}')
        for name in ('classification_input_b0.json', 'classification_result_b0.json'):
            relative = f'cases/case_{i:03d}/{name}'
            if driver.filehash(folder / name) != driver.MANIFEST['baseline_sha256'][relative]:
                raise ValueError(f'Frozen B0 copy changed: case {i}')
        completed += 1
    return completed


def refresh(experiment, finalize=False):
    experiment = experiment.resolve()
    driver = load_driver(experiment)
    completed = validate_saved_results(driver)
    driver.pilot.collect_results(driver.RUN, driver.CASES)
    driver.metrics()
    if finalize:
        exit_path = experiment / 'screen_exit_code.txt'
        if not exit_path.is_file():
            raise ValueError('Cannot finalize while the inference driver is running')
        runner_exit = int(exit_path.read_text().strip())
        complete = completed == len(driver.CASES)
        completion = {'status': 'complete' if complete else 'incomplete',
            'complete': complete, 'completed_b2': completed, 'b0_reused': 16,
            'new_b0_model_requests': 0, 'gold_changed': False,
            'paid_execution_started': True, 'runner_exit_code': runner_exit,
            'reporting_recovered': bool(runner_exit),
            'verification': 'Frozen evidence, B0, Gold, reviewed Q&A and classification fingerprints checked offline.'}
        driver.write(driver.RUN / 'completion.json', completion)
        driver.write(experiment / 'completion.json', completion)
    print(f'Offline report refreshed: {completed}/16 validated B2 results; no model requests.', flush=True)
    return completed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    refresh(args.experiment, args.finalize)
