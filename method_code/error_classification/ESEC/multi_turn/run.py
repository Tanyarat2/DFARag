"""Run MESEC (multi-turn ESEC) = the frozen multi-turn engine (run_multiturn.py) + the MESEC changes.

All MESEC changes are always on (fixed in this file); settings (input, model, budget, output) in error_classification/conf/MESEC.yaml.
All prompt texts: prompts.py. Nothing frozen is edited. At runtime this:
  0. hides the recorded query rewrite from every stage (hide_rewritten_query) unless --show-rewrite is typed
     (opt-in: rewrite as interpretation hint + retrieval query-drift check); reads .jsonl input too,
  1. builds StagedFailureClassifier with CLASSIFIER_OPTIONS (below),
  2. swaps in the core-need resolver (resolver.py),
  3. retrieval_mt: multi-turn E5/E6 definitions + optional recorded-query check (retrieval.py),
  4. e8_prof: professor E8 rule, no E8 when E7 explains it (reranking.py),
  5. e12_extended / unverified_subject_to_null: generation changes (generation.py).
Inputs, model, budget and output come from the "run" section of MESEC.yaml; any run_multiturn.py flag typed in the
terminal overrides it. Preparation only (no model calls) unless --execute is typed.
After the run, mesec_manifest.json records the version, options and config hash.

  python -m error_classification.ESEC.multi_turn.run                 # prepare only, free
  python -m error_classification.ESEC.multi_turn.run --execute       # paid (needs the user's go)
  python -m error_classification.ESEC.multi_turn.run --execute --output <other folder>
"""
import functools
import hashlib
import json
import sys
from pathlib import Path

from error_classification.evidence_staged_method import run_multiturn
from error_classification.evidence_staged_method.pipeline import staged
from error_classification.evidence_staged_method.evidence import conversation_scope
from error_classification.ESEC.multi_turn import resolver, retrieval, reranking, generation, conditions, history_trim

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'error_classification/conf/MESEC.yaml'


def load_config():
    import yaml
    return yaml.safe_load(CONFIG.read_text())


REWRITE_KEYS = ('rewritten_question',)
REWRITE_POLICY = 'mt_v1_hide_rewritten_query_v1'
# Opt-in (2026-12-16, user's team: "include the rewrite so we can know whether it understood correctly or wrong"):
# --show-rewrite keeps the recorded rewrite (= the query retrieval used, field rewritten_query, checked on all 284
# RAG_N turns) for every stage as the frozen engine's fallible interpretation hint, and turns on the retrieval
# query-drift check (retrieval.py). Without the flag everything is byte-identical to before.
SHOW_REWRITE_POLICY = 'mesec_show_rewritten_query_v1'
SHOW_REWRITE_FIELDS = ('rewritten_query',)
REWRITE = {'show': False}
# Opt-in (2026-12-17, user): --no-gold withholds every gold / reference input from the classifier, to test whether B2
# helps when the classifier cannot read the answer key. The judge already marked the answer as failed; the classifier
# must say WHY without knowing the right answer. Removed: gold_answer (reference answer), source_documents (gold docs),
# indexed chunks that are not retrieved records, recorded_answerability + its provenance, --answerability-tasks.
# Labels that need gold docs (E4 document rule, E7/E8 rank rules) cannot be assessed: score E5/E6 and E9-E16 only.
# Without the flag everything is byte-identical to before.
NO_GOLD_POLICY = 'mesec_no_gold_v1'
GOLD = {'withhold': False}
NO_GOLD_META = ('recorded_answerability', 'answerability_provenance')


def strip_gold(case):
    """Copy of the case without any gold / reference input (see NO_GOLD_POLICY)."""
    case = dict(case)
    case['gold_answer'] = None
    case['source_documents'] = None
    retrieved = {p.get('chunk_id') for p in case.get('retrieved_candidates') or []}
    if case.get('indexed_chunks') is not None:
        case['indexed_chunks'] = [p for p in case['indexed_chunks'] if p.get('chunk_id') in retrieved]
    case['trace_status'] = dict(case.get('trace_status') or {}, source_documents='withheld: no-gold mode')
    meta = case.get('pipeline_metadata')
    if isinstance(meta, dict):
        case['pipeline_metadata'] = {k: v for k, v in meta.items() if k not in NO_GOLD_META}
    return case


def strip_rewrite(case):
    """Copy of the case with the recorded query rewrite removed (team decision 2026-12-08):
    no classifier stage sees it, neither the frozen interpretation hint nor the retrieval query check."""
    case = dict(case)
    for key in REWRITE_KEYS:
        case.pop(key, None)
    meta = case.get('pipeline_metadata')
    if isinstance(meta, dict) and 'rewritten_question_source' in meta:
        case['pipeline_metadata'] = {k: v for k, v in meta.items() if k != 'rewritten_question_source'}
    return case


# MESEC method, fixed in code (2026-12-08, user): every change is always on. Only run settings live in MESEC.yaml.
# Engine options: unanswerable shortcut on; the rest are off because the multi-turn path has no main label
# (compact primary prompt, E7 document rule), ignores it (compact generation prompt), or refuses it (chunking anchor).
CLASSIFIER_OPTIONS = dict(unanswerable_shortcut=True, compact_primary_prompt=False, compact_generation_prompt=False,
                          chunking_anchor_rule=False, e7_document_rule=False)
# Recorded-rewrite check in retrieval: empty = off (team decision: the rewrite is not used in classification).
RETRIEVAL_QUERY_FIELDS = ()


def read_jsonl_input(load):
    """Let the frozen loader read a .jsonl file (one record per line, the 2026-12-08 Failure_data export).
    The lines are turned into the JSON list the loader expects, in a temporary file; the input is not changed."""
    @functools.wraps(load)
    def wrapper(path, **kwargs):
        path = Path(path)
        if path.suffix != '.jsonl':
            return load(path, **kwargs)
        import tempfile
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        with tempfile.TemporaryDirectory() as tmp:
            as_json = Path(tmp) / (path.stem + '.json')
            as_json.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
            return load(as_json, **kwargs)
    wrapper._mesec_jsonl = True
    return wrapper


def install(config=None):
    options = dict(CLASSIFIER_OPTIONS)
    if not getattr(run_multiturn.load_mtrag_cases, '_mesec_jsonl', False):
        run_multiturn.load_mtrag_cases = read_jsonl_input(run_multiturn.load_mtrag_cases)
    original = staged.StagedFailureClassifier
    if getattr(original, '_mesec', False):
        return
    class MesecClassifier(original):
        _mesec = True
        def __init__(self, runner, **kwargs):
            for key, value in options.items():
                if key in kwargs and kwargs[key] != value and kwargs[key] is not False:
                    raise ValueError(f'MESEC option conflict: {key}')
                kwargs[key] = value
            super().__init__(runner, **kwargs)
        def classify(self, case):
            if not REWRITE['show'] and isinstance(case, dict):
                case = strip_rewrite(case)
            if GOLD['withhold'] and isinstance(case, dict):
                case = strip_gold(case)
            if isinstance(case, dict) and case.get('pipeline_metadata'):
                history_trim.remember(self.runner, case)      # used only if the provider refuses a prompt as too long
            if isinstance(case, dict):     # B1/B2: advisory block for this turn; B0 / no packet: runner unchanged
                self.runner = conditions.wrap_for_case(self.runner, case.get('case_id'), case)
            return super().classify(case)
    staged.StagedFailureClassifier = MesecClassifier
    conversation_scope.resolve_information_need = history_trim.remembering(resolver.resolve_information_need)
    generation.install_e12()
    generation.install_subjects()
    retrieval.install(RETRIEVAL_QUERY_FIELDS)
    retrieval._CONFIG['retrieval_query_fields'] = SHOW_REWRITE_FIELDS if REWRITE['show'] else tuple(RETRIEVAL_QUERY_FIELDS)
    retrieval.install_e4_document_rule()
    reranking.install()


def output_dir(argv):
    return Path(argv[argv.index('--output') + 1]) if '--output' in argv else None


RUN_FLAGS = {'input': '--input', 'history_evidence': '--history-evidence', 'answerability_tasks': '--answerability-tasks',
             'output': '--output', 'model': '--model', 'api_base_url': '--api-base-url', 'api_key_env': '--api-key-env',
             'temperature_policy': '--temperature-policy', 'spend_budget_usd': '--spend-budget-usd'}


def with_config_defaults(argv, run):
    """Add the config's run settings for every flag not typed in the terminal."""
    typed = {a.split('=', 1)[0] for a in argv if a.startswith('--')}
    extra = []
    for key, flag in RUN_FLAGS.items():
        if run.get(key) is None or flag in typed:
            continue
        if key == 'spend_budget_usd' and '--execute' not in typed:
            continue                      # budget only matters for a paid run
        extra += [flag, str(run[key])]
    if run.get('all_cases') and not typed & {'--all-cases', '--limit', '--case-ids', '--case-ids-file'}:
        extra.append('--all-cases')
    return argv + extra


def load_key(run):
    """Put the API key into this process from the key file if it is not set (value never printed)."""
    import os
    env, key_file = run.get('api_key_env'), ROOT / run.get('key_file', '.envrc')
    if env and not os.environ.get(env) and key_file.is_file():
        from dotenv import dotenv_values
        value = dotenv_values(key_file).get(env)
        if value:
            os.environ[env] = value


def pop_flag(argv, flag):
    if flag not in argv:
        return argv, None
    i = argv.index(flag)
    return argv[:i] + argv[i + 2:], argv[i + 1]


def drop_option(argv, name):
    """argv without `name` and the values that follow it (up to the next --flag)."""
    out, skip = [], False
    for a in argv:
        if a == name:
            skip = True
            continue
        if skip and not a.startswith('--'):
            continue
        skip = False
        out.append(a)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, condition = pop_flag(argv, '--condition')
    argv, evidence = pop_flag(argv, '--condition-evidence')
    conditions.configure(condition or 'B0', evidence)
    # B1/B2 evidence wording (evidence_use.py): new wording by default since 2026-12-19; --old-evidence-prompt gives the
    # old "ADVISORY ONLY" block (byte-identical to every B1/B2 run before 2026-12-19). --evidence-use is accepted (no-op).
    if '--old-evidence-prompt' in argv and '--evidence-use' in argv:
        raise SystemExit('use either --old-evidence-prompt or --evidence-use, not both')
    conditions.EVIDENCE['on'] = '--old-evidence-prompt' not in argv
    argv = [a for a in argv if a not in ('--evidence-use', '--old-evidence-prompt')]
    REWRITE['show'] = '--show-rewrite' in argv           # opt-in, see SHOW_REWRITE_POLICY
    argv = [a for a in argv if a != '--show-rewrite']
    config = load_config()
    run = config.get('run', {})
    argv = with_config_defaults(argv, run)
    GOLD['withhold'] = '--no-gold' in argv               # opt-in, see NO_GOLD_POLICY
    argv = [a for a in argv if a != '--no-gold']
    if GOLD['withhold']:
        argv = drop_option(argv, '--answerability-tasks')
    if '--execute' in argv:
        load_key(run)
    install(config)
    out = output_dir(argv)
    created_here = out is not None and not out.exists()
    try:
        run_multiturn.main(argv)
    finally:
        # Only label a folder this invocation created; never overwrite an older run's manifest.
        if created_here and out.exists():
            (out / 'mesec_manifest.json').write_text(json.dumps({
                'version': config.get('version', 'MESEC'), 'classifier_options': CLASSIFIER_OPTIONS,
                'resolver_policy': resolver.POLICY, 'e12_policy': generation.E12_POLICY,
                'claim_subject_policy': generation.SUBJECT_POLICY, 'retrieval_policy': retrieval.POLICY,
                'retrieval_query_fields': list(retrieval._CONFIG['retrieval_query_fields']), 'e4_policy': retrieval.E4_POLICY, 'e8_policy': reranking.POLICY,
                'rewrite_policy': SHOW_REWRITE_POLICY if REWRITE['show'] else REWRITE_POLICY,
                **({'gold_policy': NO_GOLD_POLICY} if GOLD['withhold'] else {}),
                'config_path': str(CONFIG.relative_to(ROOT)), 'config_sha256': hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                'condition': conditions.manifest(), 'argv': argv}, indent=2))


if __name__ == '__main__':
    main()
