"""Build B0+B2 evidence packages from a pair-probe run and check them with the U1 adapter. Free: no API call.

  /usr/bin/python3.12 -B question_generation_workflow/b2_label_pair_probe/build_b2_packages.py \
      --run question_generation_workflow/b2_label_pair_probe/runs/tuning50_v7_goldfree_r1 \
      --output question_generation_workflow/b2_label_pair_probe/b2_packages/tuning50_v7_goldfree_r1 [--dry-classify 3383]

For every case of the run:
  1. builds the package (to_b2_package.py) and validates it with U1's B2 schema (b2_package) and condition rules;
  2. checks it holds no gold field and no label code (E1-E16);
  3. writes <output>/<case>.json and <output>/summary.json (refuses to overwrite).
--dry-classify CASE[,CASE]: also classify those cases as B0 and B0+B2 through U1 with a fake classifier (no network),
and check that B0 prompts carry no diagnostic block while B0+B2 prompts do.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import socket
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KH = ROOT / 'question_generation_workflow/b2_dynamic_method'
SMALL3 = KH / 'development/dragonball_b2_small3_20261127'
sys.path[:0] = [str(KH), str(ROOT), str(HERE.parent), str(SMALL3)]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

from b2_label_pair_probe.to_b2_package import build_package                                   # noqa: E402
from integration.condition_evidence import FrozenBase, base_projection, b2_package   # noqa: E402
from error_classification.evidence_staged_method.data.case_io import build_case_input  # noqa: E402

SOURCE = ROOT / 'dataset/singleturn/annotations_with_passages_final_answer.jsonl'
GOLD_KEYS = {'gold_answer', 'gold_documents', 'indexed_reference_chunks', 'gold_supporting_excerpt_matches',
             'source_documents', 'indexed_chunks', 'error_stage', 'error_category', 'failures', 'labels'}
LABEL = re.compile(r'\bE(1[0-6]|[1-9])\b')


def keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from keys(v)


def check_clean(package):
    leaked = GOLD_KEYS & set(keys(package))
    if 'answer' in package:   # nested 'answer' = the RAG's reply to a follow-up (schema field); top level = gold
        leaked.add('answer')
    if leaked:
        raise ValueError(f'gold or label fields in package: {sorted(leaked)}')
    generated = json.dumps(dict(state=package['dynamic_diagnostic_state'],
                                types=[q['type'] for q in package['subquestions']],
                                findings=[{k: v for k, v in f.items() if k not in ('information', 'text_quote',
                                           'supporting_original_passage_quote', 'requested_information')}
                                          for f in package['diagnostic_review_findings']]))
    if LABEL.search(generated):
        raise ValueError('a failure label code appears in the package bookkeeping')


def dry_classify(case, package):
    from run_small3 import FakeClassifier, experiment, DRY_MODEL, DRY_URL
    from integration.classifier_routing import ClassifierExperiment
    from integration.unified_classification import UnifiedClassifierRouter, ADVISORY_MARKER
    native = base_projection(case)
    router = UnifiedClassifierRouter(ClassifierExperiment.from_dict(experiment(DRY_MODEL, DRY_URL)), key_order_reference=native)
    base = FrozenBase.from_case(native)
    out = {}
    for arm, supplied in (('B0', {}), ('B2', package)):
        result = router.classify('single_turn', arm, base.condition(arm, supplied), FakeClassifier(case))
        audit = result['prompt_audit']
        out[arm] = dict(stages=len(audit), stages_with_diagnostics=[r['stage'] for r in audit if r['diagnostics_included']],
                        changed_prompts=sum(r['changed'] for r in audit), condition=result['evidence_package']['condition'],
                        diagnostic_fields=result['evidence_package']['diagnostic_fields'])
    if out['B0']['changed_prompts'] or out['B0']['stages_with_diagnostics']:
        raise AssertionError('B0 prompts differ from the native ours_v2 prompts')
    if package['subquestions'] and not out['B2']['stages_with_diagnostics']:
        raise AssertionError('B0+B2 prompts carry no diagnostic block')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-classify', default='')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    source = {str(json.loads(l)['query_id']): json.loads(l) for l in SOURCE.read_text().splitlines() if l.strip()}
    summary = dict(run=str(args.run), cases={})
    with ExitStack() as stack:   # no network at all
        stack.enter_context(patch.object(socket.socket, 'connect', side_effect=RuntimeError('network denied')))
        stack.enter_context(patch.object(socket, 'create_connection', side_effect=RuntimeError('network denied')))
        for case_dir in sorted(p for p in args.run.iterdir() if (p / 'decision.json').exists()):
            case_id = case_dir.name
            case = build_case_input(source[case_id])
            decision = json.loads((case_dir / 'decision.json').read_text())
            package = build_package(case, decision, case_dir / 'calls.jsonl')
            check_clean(package)
            FrozenBase.from_case(base_projection(case)).condition('B2', package)   # U1 condition rules
            b2_package(package)                                                    # U1 B2 schema + log consistency
            (args.output / f'{case_id}.json').write_text(json.dumps(package, ensure_ascii=False, indent=2) + '\n')
            row = dict(questions=len(package['subquestions']), types=[q['type'] for q in package['subquestions']],
                       found=sum(v == 'requested_information_found'
                                 for v in package['dynamic_diagnostic_state']['hypotheses'].values()),
                       tests_in_run=len(decision.get('tests', [])))
            if case_id in args.dry_classify.split(','):
                row['dry_classify'] = dry_classify(case, package)
            summary['cases'][case_id] = row
    rows = summary['cases'].values()
    summary['totals'] = dict(cases=len(rows), with_questions=sum(r['questions'] > 0 for r in rows),
                             questions=sum(r['questions'] for r in rows),
                             cut_by_limit=sum(r['tests_in_run'] > r['questions'] for r in rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary['totals']))
    for cid, r in summary['cases'].items():
        if 'dry_classify' in r:
            print(cid, json.dumps(r['dry_classify']))


if __name__ == '__main__':
    main()
