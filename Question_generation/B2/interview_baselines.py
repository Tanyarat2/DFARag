"""Load unchanged historical B0 and compare conditions on identical saved Gold cases."""
import json
from pathlib import Path

from .mesec_adapter import predicted_labels


ACTIVE_CODES = frozenset(('E2', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10',
                          'E12', 'E13', 'E14', 'E15', 'E16'))


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def load_b0(folder, selection, inputs):
    """Use a run's frozen B0 first, or its exact parent exchange from a V2 snapshot."""
    manifest = read(folder / 'experiment_manifest.json', {})
    parent_name = '' if manifest.get('matched_baseline') else Path(manifest.get('parent_experiment') or '').name
    parent = folder.parent / parent_name.removeprefix('b2_') if parent_name else None
    parent_selection = read(parent / 'selection.json', {}).get('selection', []) if parent else []
    parent_indices = {entry['query_id']: i for i, entry in enumerate(parent_selection, 1)}
    parent_inputs = {entry['query_id']: entry for entry in read(parent / 'inputs.json', [])} if parent else {}
    results = {}
    for i, entry in enumerate(selection, 1):
        query_id = entry['query_id']
        candidates = [folder / 'cases' / f'case_{i:03d}' / 'classification_result_b0.json']
        candidates += [folder / 'arms' / arm / 'cases' / f'case_{i:03d}' / 'classification_result_b0.json'
                       for arm in ('b1', 'b2')]
        parent_case = parent_inputs.get(query_id)
        original = inputs[query_id]
        if parent_case and query_id in parent_indices and all(
                parent_case.get(key) == original.get(key) for key in ('question', 'original_rag_answer')):
            candidates.append(parent / 'cases' / f'case_{parent_indices[query_id]:03d}' / 'classification_result_b0.json')
        results[i] = None
        for path in candidates:
            result = read(path)
            if (result is not None and result.get('case_id') == query_id
                    and (not manifest.get('matched_baseline') or result.get('engine') == 'mesec')):
                results[i] = result
                break
    return results


def labels(result):
    if result is None:
        return set()
    prediction = result.get('prediction', {})
    if 'checks' in prediction:
        return {check['code'] for check in prediction['checks'] if check.get('status') == 'supported'}
    return predicted_labels(prediction)


def attribution_state(result):
    """An empty prediction is not evidence that the known failed answer is correct."""
    if result is None:
        return 'pending', 'Not classified', 'No saved classification result is available yet.'
    if labels(result):
        return 'predicted', 'Labels predicted', 'See the saved evidence for each predicted label.'
    prediction = result.get('prediction', {})
    checks = prediction.get('checks') or []
    if any(check.get('rejected_citations') for check in checks):
        return ('citation_error', 'Citation validation failed',
                'The classifier proposed a failure, but one or more quoted spans did not match the original source. '
                'Attribution needs review; this does not establish that the original answer has no failure.')
    if any(check.get('prerequisite_error') for check in checks):
        return ('unresolved', 'Attribution unresolved',
                'Proposed failure labels did not meet their evidence prerequisites. See the saved checks.')
    status = prediction.get('attribution_status') or prediction.get('verification_status')
    if any(check.get('status') == 'unknown' for check in checks) or status in {
            'needs_review', 'insufficient_evidence', 'unresolved', 'unknown'}:
        return ('unresolved', 'Attribution unresolved',
                'No label was established from the available evidence. This does not mean that the answer is correct.')
    return ('missed', 'No label predicted',
            'The classifier returned no failure label. Compare this prediction with the human Gold below.')


def comparison_scores(results, gold_by_case, excluded=(), active_codes=None):
    """Micro scores use the same aligned, classified cases for every available condition."""
    available = [condition for condition, cases in results.items() if any(value is not None for value in cases.values())]
    aligned = [i for i, row in gold_by_case.items()
               if row.get('alignment_verified') is not False and i not in excluded
               and available and all(results[condition].get(i) is not None for condition in available)]
    scores = {}
    active = ACTIVE_CODES if active_codes is None else frozenset(active_codes)
    for condition, cases in results.items():
        if condition not in available or not aligned:
            scores[condition] = None
            continue
        tp = fp = fn = 0
        per_code = {code: [0, 0, 0] for code in active}
        for i in aligned:
            gold = set(gold_by_case[i]['gold']) & active
            predicted = labels(cases[i]) & active
            tp += len(gold & predicted)
            fp += len(predicted - gold)
            fn += len(gold - predicted)
            for code in gold | predicted:
                if code in gold and code in predicted:
                    per_code[code][0] += 1
                elif code in predicted:
                    per_code[code][1] += 1
                else:
                    per_code[code][2] += 1
        code_f1s = [2 * c[0] / (2 * c[0] + c[1] + c[2]) for c in per_code.values() if (c[0] + c[1] + c[2]) > 0]
        scores[condition] = {'cases': len(aligned), 'tp': tp, 'fp': fp, 'fn': fn,
                             'precision': tp / (tp + fp) if tp + fp else 0,
                             'recall': tp / (tp + fn) if tp + fn else 0,
                             'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                             'macro_f1': sum(code_f1s) / len(code_f1s) if code_f1s else 0}
    return aligned, scores
