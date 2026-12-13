"""Freeze V3 code, V2-native runtime and identical inputs for paired or B2-only MESEC jobs."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import sys

from common import ACTIVE_CODES, ARMS, BUDGET, VERSION, filehash, read, write

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]


def prepare(
    parent,
    output,
    python,
    reuse_cache=None,
    *,
    arms=None,
    classifier='semantic',
    mesec_model='openai/gpt-6-luna',
    import_main_baselines=False,
):
    parent, output = parent.resolve(), output.absolute()
    selected_arms = tuple(arms) if arms else tuple(ARMS)
    if any(arm not in ARMS for arm in selected_arms) or not selected_arms:
        raise ValueError('arms must be a non-empty subset of b1/b2')
    if classifier not in ('semantic', 'mesec'):
        raise ValueError('classifier must be semantic or mesec')
    if output.exists() or output == parent or parent in output.parents:
        raise ValueError('Choose a new separate experiment directory')
    completion = read(parent / 'completion.json')
    if not completion.get('complete') or completion.get('completed_b2') != 16:
        raise ValueError('Parent V2 must have all 16 validated results')
    interpreter = python.expanduser().absolute()  # Preserve the venv executable symlink.
    if not interpreter.is_file():
        raise ValueError('Execution interpreter unavailable')
    cases = read(parent / 'run/inputs.json')
    selection = read(parent / 'selection.json')
    if len(cases) != 16 or len(selection['selection']) != 16:
        raise ValueError('Require exactly 16 frozen paired cases')
    output.mkdir(parents=True, mode=0o700)
    for name in ('.engine', '.runtime'):
        (output / name).mkdir()
    for source in HERE.glob('*.py'):
        shutil.copyfile(source, output / '.engine' / source.name)
    shutil.copytree(
        parent / '.runtime/Question_generation',
        output / '.runtime/Question_generation',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
    )
    # Overlay current repo B2 helpers so frozen runtime uses updated MESEC/B2 code.
    for helper in (
        'main_baselines.py',
        'run_mesec_matched.py',
        'condition_advisory.py',
        'condition_evidence.py',
        'interview_prompts.py',
        'json_io.py',
    ):
        src_helper = REPOSITORY / 'Question_generation/B2' / helper
        if src_helper.is_file():
            shutil.copyfile(src_helper, output / '.runtime/Question_generation/B2' / helper)
    shutil.copytree(
        parent / '.runtime/failure_classification',
        output / '.runtime/failure_classification',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'cache'),
    )
    (output / '.runtime/Failure_data').symlink_to(REPOSITORY / 'Failure_data', target_is_directory=True)
    if classifier == 'mesec':
        (output / '.runtime/error_classification').symlink_to(
            REPOSITORY / 'error_classification', target_is_directory=True
        )
    shutil.copytree(parent / 'frozen_gold', output / 'frozen_gold')
    shutil.copytree(parent / 'classifier_bases', output / 'classifier_bases')
    write(output / 'inputs.json', cases)
    write(output / 'selection.json', selection)
    spec = importlib.util.spec_from_file_location('annotation_taxonomy', REPOSITORY / 'annotate_server/failure_taxonomy.py')
    taxonomy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(taxonomy)
    definitions = {
        code: {key: taxonomy.DEFINITIONS[code][key] for key in ('name', 'stage', 'short', 'check', 'missing')}
        for code in ACTIVE_CODES
    }
    write(output / 'semantic_taxonomy.json', definitions)
    for arm in ARMS:
        for i in range(1, 17):
            folder = output / 'arms' / arm / 'cases' / f'case_{i:03d}'
            folder.mkdir(parents=True)
            for name in ('classification_input_b0.json', 'classification_result_b0.json'):
                shutil.copyfile(parent / 'run/cases' / f'case_{i:03d}' / name, folder / name)
    if import_main_baselines or classifier == 'mesec':
        sys.path.insert(0, str(REPOSITORY))
        from Question_generation.B2.main_baselines import populate_main_baselines
        populate_main_baselines(output, overwrite_b1=('b1' not in selected_arms))
    # Seed the offline tokenizer lookup with private metadata and immutable weight links.
    source_cache = parent / 'run/.cache/huggingface/hub/models--nvidia--NV-Embed-v2'
    if not source_cache.is_dir():
        raise ValueError('Verified parent offline NV-Embed cache unavailable')
    local_cache = output / 'worker_cache/huggingface/hub/models--nvidia--NV-Embed-v2'
    for source in source_cache.rglob('*'):
        target = local_cache / source.relative_to(source_cache)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.stat().st_size < 30 * 1024 * 1024:
                shutil.copyfile(source, target)
            else:
                target.symlink_to(source.resolve())
    immutable = [
        output / 'inputs.json',
        output / 'selection.json',
        output / 'semantic_taxonomy.json',
        *sorted((output / '.engine').glob('*.py')),
        *sorted((output / '.runtime').rglob('*.py')),
        *sorted((output / 'classifier_bases').glob('*.json')),
        *sorted((output / 'frozen_gold').glob('*.json')),
        *sorted((output / 'arms').glob('*/cases/*/classification_*b0.json')),
    ]
    active_codes = [f'E{i}' for i in range(4, 17)] if classifier == 'mesec' else list(ACTIVE_CODES)
    manifest = {
        'version': VERSION,
        'experiment_id': output.name,
        'parent_experiment': str(parent),
        'workers': 6,
        'total_cases': 16,
        'total_condition_jobs': 16 * len(selected_arms),
        'arms': list(ARMS),
        'run_arms': list(selected_arms),
        'classifier_engine': classifier,
        'matched_baseline': classifier == 'mesec',
        'mesec_model': mesec_model if classifier == 'mesec' else None,
        'gpu_stage_concurrency': 1,
        'model': 'openai/gpt-6-luna',
        'python': str(interpreter),
        'budget_per_condition_case': BUDGET,
        'active_codes': active_codes,
        'excluded_codes': ['E1', 'E3', 'E11'],
        'question_generation_reference_access': False,
        'human_failure_labels_in_model_input': False,
        'static_plan_frozen_before_answers': True,
        'classifier_condition_blind': True,
        'b0_source': 'main (Failure_output/B0/multi-turn, MESEC)' if (import_main_baselines or classifier == 'mesec') else 'parent',
        'b1_source': (
            'main (B1_output/multi-turn Xie questions + Failure_output/B1/multi-turn MESEC)'
            if ('b1' not in selected_arms and (import_main_baselines or classifier == 'mesec'))
            else 'native_static'
        ),
        'b1_method': (
            'Imported main B1 (Xie et al. static subquestions + MESEC).'
            if 'b1' not in selected_arms
            else 'Precommitted static diagnostic questions; Xie-inspired comparator, not an exact replication.'
        ),
        'b2_method': 'Adaptive next-question selection from previous verified diagnostic observations.',
        'b2_initial_stop_policy': 'Zero probes allowed only with exact selected-passage citations covering every user requirement; MESEC independently classifies original records without supplementary observations.',
        'semantic_policy': (
            'MESEC locked engine (esec_engine_v2) + finalize.py.'
            if classifier == 'mesec'
            else 'Annotation taxonomy; no document-count E4/E7/E8 label assignment; E9 corpus/essential-ambiguity scope.'
        ),
        'missing_original_index_policy': 'E4 unknown without verified original index availability; verified reference identity alone is insufficient.',
        'counterfactual_policy': 'At most one conditional native baseline/removal/control group; historical equivalence not certified.',
        'historical_b0_policy': (
            'Imported unchanged from main Failure_output/B0.'
            if (import_main_baselines or classifier == 'mesec')
            else 'Copied unchanged for context; not a same-policy causal baseline for V3.'
        ),
        'primary_alignment_exclusion': [15],
        'new_model_requests_during_preparation': 0,
        'sha256': {str(p.relative_to(output)): filehash(p) for p in immutable},
        'parent_completion_sha256': filehash(parent / 'completion.json'),
        'preparation_source_sha256': {p.name: filehash(p) for p in HERE.glob('*.py')},
    }
    if reuse_cache is not None:
        reuse_cache = reuse_cache.resolve()
        prior = read(reuse_cache / 'experiment_manifest.json')
        if read(reuse_cache / 'inputs.json') != cases or prior['model'] != manifest['model'] or prior['budget_per_condition_case'] != BUDGET:
            raise ValueError('Reuse requires identical original inputs, model and budget')
        if not (reuse_cache / 'screen_exit_code.txt').is_file():
            raise ValueError('Stop the smoke run before reusing its request caches')
        native = {p: h for p, h in prior['sha256'].items() if p.startswith('.runtime/')}
        # This adapter never executes native retrieval/reranking/generation. Its
        # B2 zero-probe handling cannot change an exact native request/cache hit.
        adapters = {'.runtime/Question_generation/B2/run_mesec_matched.py'}
        if any(manifest['sha256'].get(p) != h for p, h in native.items() if p not in adapters):
            raise ValueError('Native stage implementation changed; do not reuse its outputs')
        if (reuse_cache / '.request_cache').is_dir():
            shutil.copytree(reuse_cache / '.request_cache', output / '.request_cache')
        manifest.update(
            cache_identity_experiment=prior.get('cache_identity_experiment', prior['experiment_id']),
            native_cache_parent=str(reuse_cache),
            cache_reuse_policy='Only exact request identities; all replies revalidated. No interview decisions or classifications imported.',
        )
    write(output / 'experiment_manifest.json', manifest)
    write(output / 'completion.json', {'status': 'prepared_not_run', 'completed_jobs': 0, 'total_jobs': 16 * len(selected_arms)})
    print(f'Prepared {output}: run_arms={list(selected_arms)}, classifier={classifier}, 16 cases, 6 workers; zero model calls.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--reuse-cache', type=Path)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--classifier', choices=('semantic', 'mesec'), default='semantic')
    parser.add_argument('--mesec-model', default='openai/gpt-6-luna')
    parser.add_argument('--import-main-baselines', action='store_true')
    args = parser.parse_args()
    prepare(
        args.parent,
        args.output,
        args.python,
        args.reuse_cache,
        arms=args.arms,
        classifier=args.classifier,
        mesec_model=args.mesec_model,
        import_main_baselines=args.import_main_baselines,
    )
