"""Build an offline, read-only comparison of exported annotator results."""
import argparse
import hashlib
import json
from pathlib import Path

from make_annotation import MARKDOWN_LIBRARIES, build_data
from failure_taxonomy import DEFINITIONS, EXTRA_TYPES, LEGACY_TYPES
from conversation_numbers import registry

ROOT = Path(__file__).resolve().parents[1]
LEGACY_RUNS = {"Vector": "convos_vector_q3_32b", "HippoRag": "convos_hipporag_q3_32b",
               "Raptor": "convos_raptor_q3_32b", "SelfRAG": "convos_selfrag_q3_32b"}
RUNS = {method: f"C_{method}_q3_32b" for method in LEGACY_RUNS}
CONVERSATION_RUNS = {method: f"Conversation_{method}" for method in ('HippoRag', 'Raptor')}
RAG_RUNS = {"Raptor": "Raptor"}
ANNOTATORS = ("PS", "KH", "WN")


def runs_for_dataset(dataset='C_', runs_dir=None):
    if dataset == 'C_':
        return RUNS
    if dataset == 'convos_':
        return LEGACY_RUNS
    if dataset == 'Conversation_':
        return CONVERSATION_RUNS
    if dataset == 'RAG':
        if runs_dir is None:
            return RAG_RUNS
        runs_dir = Path(runs_dir)
        reserved = set(RUNS.values()) | set(LEGACY_RUNS.values()) | set(CONVERSATION_RUNS.values())
        found = {}
        if not runs_dir.is_dir():
            return found
        for folder in sorted(runs_dir.iterdir(), key=lambda path: path.name.casefold()):
            family_name = folder.name.casefold()
            if (not folder.is_dir() or folder.name in reserved or folder.name.startswith('_') or
                    family_name.startswith(('c_', 'convos_', 'conversation_'))):
                continue
            if not ((folder / 'input.json').is_file() or any(folder.glob('out.mtrag*.json'))):
                continue
            rag_name = 'Raptor' if folder.name == 'Raptor' else None
            input_path = folder / 'input.json'
            if input_path.is_file():
                try:
                    sample = json.loads(input_path.read_text(encoding='utf-8-sig'))
                    first = sample[0] if isinstance(sample, list) and sample else {}
                    metadata = first.get('metadata', {}) if isinstance(first, dict) else {}
                    rag_name = rag_name or metadata.get('rag')
                except (OSError, ValueError, TypeError):
                    pass
            if not rag_name and 'rag' not in folder.name.casefold():
                continue
            # The run folder remains the stable key used by saved annotations;
            # its folder name is also the method label shown in both pages.
            found[folder.name] = folder.name
        return found
    raise ValueError('Choose dataset C_, convos_, Conversation_ or RAG.')


def labelled(record):
    # Review completion and flags are independent of a saved decision.
    return bool(record.get("failure_types") or record.get("failure_type") or
                record.get("human_label"))


def skip_incorrect(record):
    types = record.get('failure_types') or [record.get('failure_type')]
    return len(types) == 1 and types[0] in ('not_a_failure', 'excluded')


def annotation_version(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def read_annotations(folder, run):
    profiles, warnings = {name: {} for name in ANNOTATORS}, []
    # Both datasets can keep exports in the same method folder. Never combine them.
    inactive = set()
    for method, legacy in LEGACY_RUNS.items():
        family = (RUNS.get(method), legacy, CONVERSATION_RUNS.get(method), RAG_RUNS.get(method))
        if run in family:
            inactive.update(candidate for candidate in family if candidate and candidate != run)
    for path in sorted(folder.glob("*.json")):
        if not path.name.startswith("annotations_" + run + "_"):
            if any(path.name.startswith("annotations_" + other + "_") for other in inactive):
                continue
            warnings.append(f"Skipped {folder.name}/{path.name}: filename belongs to another run.")
            continue
        name = path.stem.rsplit("_", 1)[-1]
        if name not in profiles:
            warnings.append(f"Skipped {path.name}: unknown annotator.")
            continue
        for record in json.loads(path.read_text(encoding="utf-8-sig")):
            if record.get("annotator", name) != name:
                raise ValueError(f"Annotator mismatch in {path}")
            key = f'{record["id"]}#{int(record["turn"])}'
            if key in profiles[name]:
                raise ValueError(f"Duplicate annotation {key} in {path}")
            profiles[name][key] = record
    return profiles, warnings


def build_review(results, runs, load_data=None, dataset='C_'):
    selected_runs = runs_for_dataset(dataset, runs)
    rows, warnings, sources = [], [], []
    overview = {"annotators": {name: {"total": 0, "by_method": {}, "error_turns": 0,
                "label_counts": dict.fromkeys(DEFINITIONS, 0),
                "outcomes": dict.fromkeys([*EXTRA_TYPES, 'correctness_only', 'other_labels'], 0)}
                for name in ANNOTATORS},
                "cohort": "all_annotators", "total_annotations": 0,
                "annotated_turns": 0, "all_annotators": 0}
    for method, run in selected_runs.items():
        run_dir = runs / run
        if not run_dir.is_dir() or not ((run_dir / 'input.json').is_file() or
                                       any(run_dir.glob('out.mtrag*.json'))):
            warnings.append(f"{method} / {run}: no run input or judge output; skipped.")
            for name in ANNOTATORS:
                overview['annotators'][name]['by_method'][method] = 0
            continue
        profiles, messages = read_annotations(results / method, run)
        warnings.extend(messages)
        decided = {name: {key for key, record in profiles[name].items() if labelled(record)}
                   for name in ANNOTATORS}
        shared_keys = set.intersection(*decided.values())
        shared_count = len(shared_keys)
        for name in ANNOTATORS:
            person = overview['annotators'][name]
            person['by_method'][method] = shared_count
            person['total'] += shared_count
            for key in shared_keys:
                record = profiles[name][key]
                codes = set(record.get('failure_types') or
                            ([record['failure_type']] if record.get('failure_type') else []))
                person['error_turns'] += bool(codes.intersection(DEFINITIONS))
                for code in codes.intersection(DEFINITIONS):
                    person['label_counts'][code] += 1
                for code in codes.intersection(EXTRA_TYPES):
                    person['outcomes'][code] += 1
                if not codes:
                    person['outcomes']['correctness_only'] += 1
                elif not codes.intersection([*DEFINITIONS, *EXTRA_TYPES]):
                    person['outcomes']['other_labels'] += 1
        overview['total_annotations'] += shared_count * len(ANNOTATORS)
        overview['annotated_turns'] += shared_count
        overview['all_annotators'] += shared_count
        data = load_data(run_dir) if load_data else build_data(run_dir, live=True)
        sources.append({"method": method, "run": run, "judge": data["coverage"]["mtrag"]["source"]})
        first_incorrect = {}
        incorrect = {}
        for row in sorted(data['rows'], key=lambda row: row['turn']):
            if row['judges']['mtrag']['label'] == 'incorrect':
                first_incorrect[row['id']] = min(first_incorrect.get(row['id'], row['turn']), row['turn'])
                incorrect.setdefault(row['id'], []).append(row)
        targets, exhausted = {}, set()
        for cid, candidates in incorrect.items():
            target = next((row for row in candidates if not all(
                skip_incorrect(profiles[name].get(row['key'], {})) for name in ANNOTATORS)), None)
            if target is None:
                # Keep one completed entry when every incorrect turn was dismissed.
                target = candidates[-1]
                exhausted.add(cid)
            targets[cid] = target['turn']
        for row in sorted(data["rows"], key=lambda row: (
                int(row["conversation_number"][1:]), row["turn"])):
            annotations = {name: profiles[name].get(row["key"], {}) for name in ANNOTATORS}
            count = sum(labelled(record) for record in annotations.values())
            is_first = first_incorrect.get(row['id']) == row['turn']
            is_target = targets.get(row['id']) == row['turn']
            queue_annotators = list(ANNOTATORS) if is_target and row['id'] not in exhausted else []
            rows.append({**{k: row[k] for k in (
                "id", "conversation_number", "turn", "question", "answer", "gold", "gold_support",
                "retrieval_context", "selected_passages", "contexts", "corpus_collection")},
                "key": method + ":" + row["key"], "method": method,
                "judge_label": row["judges"]["mtrag"]["label"],
                "answerability": row.get('answerability'),
                "selected_context_source": row.get('selected_context_source'),
                "first_incorrect": is_first,
                "conversation_target": is_target,
                "conversation_exhausted": is_target and row['id'] in exhausted,
                "queue_annotators": queue_annotators,
                "annotations": annotations, "labelled_count": count,
                "annotation_versions": {name: annotation_version(annotations[name] or None)
                                        for name in ANNOTATORS}})
    return {"rows": rows, "warnings": warnings, "sources": sources, "dataset": dataset,
            "overview": overview,
            "annotators": ANNOTATORS,
            "legacy_failure_labels": LEGACY_TYPES,
            "labels": {code: value["name"] for code, value in DEFINITIONS.items()}}


def annotation_snapshot(data):
    snapshot = {"rows": [{key: row[key] for key in (
        'key', 'id', 'turn', 'method', 'conversation_number', 'annotations',
        'annotation_versions', 'labelled_count', 'judge_label', 'first_incorrect', 'queue_annotators',
        'conversation_target', 'conversation_exhausted')} for row in data['rows']],
        "warnings": data['warnings'], "sources": data['sources'], "overview": data['overview'],
        "dataset": data.get('dataset', 'C_')}
    snapshot['version'] = annotation_version(snapshot)
    return snapshot


def render(data):
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(
        "\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return Path(__file__).with_name("result_review_template.html").read_text(
        encoding="utf-8").replace("__MARKDOWN_LIBRARIES__", MARKDOWN_LIBRARIES).replace(
        "__REVIEW_DATA__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "Annotate_result")
    parser.add_argument("--runs", type=Path, default=ROOT / "judge_run" / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "Annotate_result" / "review.html")
    parser.add_argument("--dataset", choices=('C_', 'convos_', 'Conversation_', 'RAG'), default='C_')
    args = parser.parse_args()
    data = build_review(args.results, args.runs, dataset=args.dataset)
    args.output.write_text(render(data), encoding="utf-8")
    args.output.with_name('conversation_numbers.json').write_text(
        json.dumps(registry(), indent=2) + '\n', encoding='utf-8')
    print(f"Created {args.output}")
    for method in runs_for_dataset(args.dataset, args.runs):
        rows = [r for r in data["rows"] if r["method"] == method]
        print(f"{method}: {sum(r['first_incorrect'] for r in rows)} first incorrect, "
              f"{sum(r['labelled_count'] > 0 for r in rows)} annotated, {len(rows)} review turns")
    for warning in data["warnings"]:
        print(warning)


if __name__ == "__main__":
    main()
