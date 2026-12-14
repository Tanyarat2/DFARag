"""Offline comparison and verification for the corrected classifier-only run."""
from collections import Counter
import json

from reclassify56 import EXP, MODEL, SOURCE, imports, read, validate, write


def verify():
    manifest = validate()
    imports()
    from report import render
    current = render(EXP)
    old = read(SOURCE / 'report/gold_metrics.json')
    files = sorted((EXP / 'arms/b2/cases').glob('*/classification_result.json'))
    metadata, e9, technical, baseline_technical, old_technical = [Counter() for _ in range(5)]
    problems = []
    for path in files:
        number = int(path.parent.name.removeprefix('case_'))
        result = read(path)
        assert result['model'] == MODEL
        assert result['experiment_settings']['engine_fingerprint'] == manifest['engine_fingerprint']
        basis = result['prediction']['answerability_assessment']['answerability_basis']
        assert basis['metadata_provenance']['status'] == 'verified'
        assert basis['metadata_status'] == ('invalid' if number == 15 else 'verified')
        metadata[basis['metadata_status']] += 1
        e9[result['prediction']['e9_assessment']['status']] += 1
        final = result['prediction']['final_detection']
        technical[str(final.get('technical_validation_passed'))] += 1
        if final.get('technical_validation_passed') is False:
            problems.append({'case': number, 'technical_errors': final.get('technical_errors')})
        for arm, counter, f in [
            ('b0', baseline_technical, SOURCE / 'cases' / path.parent.name / 'classification_result_b0.json'),
            ('old_b2', old_technical, SOURCE / 'arms/b2/cases' / path.parent.name / 'classification_result.json')]:
            if f.exists():
                counter[str(read(f)['prediction'].get('final_detection', {}).get('technical_validation_passed'))] += 1
    summary = {
        'complete': len(files) == 100, 'classified_b2': len(files),
        'classifier_model': MODEL, 'classification_only': True,
        'source_interviews_unchanged': True, 'source_run_unchanged': True,
        'mesec_engine_fingerprint_unchanged': True,
        'source_proofs_verified': len(files), 'metadata_statuses': dict(metadata),
        'e9_assessment_statuses': dict(e9),
        'new_classifier_technical_validation': dict(technical),
        'old_classifier_technical_validation': dict(old_technical),
        'main_b0_technical_validation': dict(baseline_technical),
        'new_qg_calls': 0, 'new_native_rag_calls': 0,
        'current_common_cases': current['aligned_paired_cases'],
        'current_scores': current['aligned_paired_scores'],
        'previous_run_common_cases': old['aligned_paired_cases'],
        'previous_run_scores': old['aligned_paired_scores'],
        'technical_review_cases': problems,
        'interpretation': 'Two factors changed together: metadata preparation and classifier model. This does not separate their individual causal effects.',
    }
    gold_positive = [code for code, arms in current['per_label_aligned'].items()
                     if arms['b0']['tp'] + arms['b0']['fn'] > 0]
    def fixed_macro(metrics, arm):
        values = [metrics['per_label_aligned'][code][arm] for code in gold_positive]
        return sum(2*x['tp']/(2*x['tp']+x['fp']+x['fn']) for x in values)/len(values)
    summary['macro_diagnostic'] = {
        'policy': 'Supplemental only: same gold-positive label set for every condition; published scoring unchanged',
        'labels': gold_positive,
        'current': {arm: fixed_macro(current, arm) for arm in ['b0','b1','b2']},
        'previous_b2': fixed_macro(old, 'b2'),
        'warning': 'Published macro excludes labels absent from both gold and predictions, so its denominator can differ by condition.',
    }
    write(EXP / 'comparison_previous_b2.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'technical_review_cases'}, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    verify()
