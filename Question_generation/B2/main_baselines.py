"""Import friend's B0 and B1 (Xie questions + MESEC classifications) from main."""
from __future__ import annotations

import argparse
import json
import mmap
import re
import subprocess
from pathlib import Path
from typing import Any

from .json_io import write_json

ROOT = Path(__file__).resolve().parents[2]

METHOD_TO_FILE = {
    'Raptor_N': 'Raptor_N',
    'Raptor': 'Raptor_N',
    'HippoRag_N': 'HippoRag_N',
    'HippoRag': 'HippoRag_N',
    'Vector_N': 'Vector_N',
    'Vector': 'Vector_N',
    'SelfRAG_N': 'SelfRAG_N',
    'SelfRAG': 'SelfRAG_N',
}

REVIEW_PREDICTION_KEYS = (
    'method', 'engine', 'classifier_engine', 'validation_policy', 'taxonomy_revision',
    'final_detection', 'failures', 'supported_failures', 'all_supported_failures',
    'automatically_assigned_failures', 'unresolved_failures', 'rejected_failures',
    'invalid_labels', 'primary_failure', 'primary_stage', 'primary_assessment',
    'attribution_status', 'verification_status', 'key_points',
    'label_assessments', 'label_evidence',
    'pipeline_diagnostics', 'pipeline_explanations', 'pipeline_failures',
    'e9_assessment', 'answer_defect', 'answerability_assessment', 'retrieval_answerability',
    'selected_stages', 'failures_by_stage', 'label_check_status',
    'unresolved_alternatives', 'missing_evidence', 'limitations', 'target_identity',
)


def main_case_id(query_id: str) -> str:
    """Normalize Native16 query_id (e.g. HippoRag_N:abc#2) to main key (HippoRag:abc#2)."""
    if ':' not in query_id:
        return query_id
    prefix, rest = query_id.split(':', 1)
    return f'{prefix.removesuffix("_N")}:{rest}'


def _read_json_or_git(rel_path: str, git_ref: str = 'origin/main') -> Any:
    """Read local JSON if present and non-empty, otherwise stream from git_ref."""
    local = ROOT / rel_path
    if local.is_file() and local.stat().st_size > 2:
        try:
            return json.loads(local.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            pass
    raw = subprocess.check_output(
        ['git', 'show', f'{git_ref}:{rel_path}'],
        cwd=ROOT,
        text=True,
        encoding='utf-8',
    )
    return json.loads(raw)


def compact_mesec_prediction(raw_pred: dict[str, Any]) -> dict[str, Any]:
    """Keep all reviewable MESEC fields while dropping multi-MB raw prompt dumps."""
    compact = {k: raw_pred[k] for k in REVIEW_PREDICTION_KEYS if k in raw_pred}
    compact['classifier_engine'] = 'mesec'
    return compact


_STRUCT_RE = re.compile(rb'["{}]')
_STR_RE = re.compile(rb'[\\"]')


def _extract_object_at(buf, start: int) -> bytes:
    """Slice one balanced JSON object starting at buf[start] == ord('{')."""
    depth = 0
    in_str = False
    pos = start
    n = len(buf)
    while pos < n:
        if in_str:
            m = _STR_RE.search(buf, pos)
            if m is None:
                break
            idx = m.start()
            if buf[idx] == 92:
                pos = idx + 2
            else:
                in_str = False
                pos = idx + 1
        else:
            m = _STRUCT_RE.search(buf, pos)
            if m is None:
                break
            idx = m.start()
            ch = buf[idx]
            if ch == 34:
                in_str = True
                pos = idx + 1
            elif ch == 123:
                depth += 1
                pos = idx + 1
            else:
                depth -= 1
                pos = idx + 1
                if depth == 0:
                    return bytes(buf[start:pos])
    raise ValueError('Unterminated JSON object')


def _extract_from_mmap(local: Path, target_keys: set[str]) -> dict[str, Any]:
    """Zero-copy mmap search for target top-level keys in a local JSON dict file."""
    found: dict[str, Any] = {}
    with local.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for key in target_keys:
            for needle in (f'"{key}": {{'.encode('utf-8'), f'"{key}":{{'.encode('utf-8')):
                pos = mm.find(needle)
                if pos != -1:
                    obj_start = mm.find(b'{', pos + len(key) + 2)
                    if obj_start != -1:
                        raw_obj = _extract_object_at(mm, obj_start)
                        found[key] = compact_mesec_prediction(json.loads(raw_obj.decode('utf-8')))
                        break
    return found


def _extract_pretty_from_stream(stream, target_keys: set[str]) -> dict[str, Any]:
    """Fast line-based extractor for pretty-printed top-level JSON dicts (1- or 2-space indent)."""
    wanted = set(target_keys)
    found: dict[str, Any] = {}
    capturing_key: str | None = None
    closing_indent: bytes = b''
    chunks: list[bytes] = []
    for line in stream:
        if capturing_key is None:
            if not wanted:
                break
            if len(line) > 5 and line[0] == 32 and (line[1] == 34 or (line[1] == 32 and line[2] == 34)):
                q1 = 1 if line[1] == 34 else 2
                sep = line.find(b'": {', q1)
                if sep != -1:
                    key = line[q1 + 1:sep].decode('utf-8', errors='replace')
                    if key in wanted:
                        capturing_key = key
                        closing_indent = line[:q1]
                        chunks = [b'{\n']
        else:
            stripped = line.rstrip(b'\r\n')
            if stripped == closing_indent + b'},' or stripped == closing_indent + b'}':
                chunks.append(b'}')
                raw_obj = b''.join(chunks)
                chunks = []
                found[capturing_key] = compact_mesec_prediction(json.loads(raw_obj.decode('utf-8')))
                wanted.discard(capturing_key)
                capturing_key = None
            else:
                chunks.append(line)
    return found


def _extract_cases_from_file_or_git(rel_path: str, target_keys: set[str], git_ref: str = 'origin/main') -> dict[str, Any]:
    """Extract compact MESEC predictions for target_keys from local file (mmap) or git_ref stream."""
    local = ROOT / rel_path
    if local.is_file() and local.stat().st_size > 2:
        try:
            return _extract_from_mmap(local, target_keys)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    proc = subprocess.Popen(
        ['git', 'show', f'{git_ref}:{rel_path}'],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None
        return _extract_pretty_from_stream(proc.stdout, target_keys)
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stderr:
            proc.stderr.close()


def _load_main_classifications(
    selection: list[dict[str, Any]],
    folder_prefix: str,
    condition: str,
    source_tag: str,
    *,
    question_model: str | None = None,
    git_ref: str = 'origin/main',
) -> dict[int, dict[str, Any]]:
    by_method: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for number, entry in enumerate(selection, 1):
        method_file = METHOD_TO_FILE[entry['source_method']]
        by_method.setdefault(method_file, []).append((number, entry))

    results: dict[int, dict[str, Any]] = {}
    for method_file, items in by_method.items():
        targets = set()
        for _, entry in items:
            targets.add(entry['query_id'])
            targets.add(main_case_id(entry['query_id']))
        extracted = _extract_cases_from_file_or_git(
            f'{folder_prefix}/error_classification_{method_file}.json',
            targets,
            git_ref=git_ref,
        )
        for number, entry in items:
            mid = main_case_id(entry['query_id'])
            pred = extracted.get(entry['query_id']) or extracted.get(mid)
            if pred is None:
                continue
            record = {
                'engine': 'mesec',
                'condition': condition,
                'source': source_tag,
                'model': 'openai/gpt-5.6-luna',
                'case_id': entry['query_id'],
                'main_case_id': mid,
                'prediction': pred,
            }
            if question_model:
                record['question_model'] = question_model
            results[number] = record
    return results


def load_main_b0_classifications(selection: list[dict[str, Any]], git_ref: str = 'origin/main') -> dict[int, dict[str, Any]]:
    """Return {case_number: wrapped_classification_result} from Failure_output/B0/multi-turn/."""
    return _load_main_classifications(
        selection, 'Failure_output/B0/multi-turn', 'b0', 'main_b0', git_ref=git_ref
    )


def load_main_b1_classifications(selection: list[dict[str, Any]], git_ref: str = 'origin/main') -> dict[int, dict[str, Any]]:
    """Return {case_number: wrapped_classification_result} from Failure_output/B1/multi-turn/."""
    return _load_main_classifications(
        selection, 'Failure_output/B1/multi-turn', 'b1', 'main_b1', question_model='gpt-6-luna', git_ref=git_ref
    )


def _b1_record_from_xie(entry: dict[str, Any], orig: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Convert one B1_output coverage_results entry into viewer-ready diagnostic_results format."""
    subqs = item.get('sub_questions_with_types') or []
    judgments = {j.get('question'): j for j in (item.get('answer_judgments') or []) if isinstance(j, dict)}
    ans_cov = item.get('answer_coverage_status') or {}
    ret_cov = item.get('retrieved_coverage_status') or {}
    passage_sup = item.get('subquestion_passage_support') or {}
    turns = []
    for idx, sq in enumerate(subqs, 1):
        qtext = sq.get('sub_question') if isinstance(sq, dict) else str(sq)
        qtype = sq.get('type', 'core') if isinstance(sq, dict) else 'core'
        j = judgments.get(qtext) or {}
        ans_status_raw = ans_cov.get(qtext) or j.get('judgment') or 'unknown'
        span = j.get('text_span')
        if span in (None, '', 'None'):
            span = ''
        ret_status_raw = ret_cov.get(qtext, 'unknown')
        ans_status = 'supported' if ans_status_raw in ('supported', 'answered') else (
            'not_found' if ans_status_raw in ('unsupported', 'unanswered') else 'unknown'
        )
        ret_status = 'supported' if ret_status_raw == 'supported' else (
            'not_found' if ret_status_raw == 'unsupported' else 'unknown'
        )
        sup_docs = passage_sup.get(qtext) if isinstance(passage_sup, dict) else None
        ret_reason = (
            f'Xie retrieved coverage: {ret_status_raw}'
            + (f' (supporting passages: {", ".join(str(x) for x in sup_docs)})' if isinstance(sup_docs, list) and sup_docs else '')
        )
        turns.append({
            'probe_id': f'xie_q{idx:02d}',
            'question': qtext,
            'response': (f'Original answer verdict: {j.get("judgment", ans_status_raw)}'
                         + (f' — "{span}"' if span else ' (no answering span in original RAG answer)')),
            'category': f'xie_{qtype}',
            'target_requirement_id': f'Xie ({qtype})',
            'question_review': {
                'accepted': True,
                'reason': f'Xie et al. static {qtype} sub-question from B1_output/multi-turn (main).',
            },
            'candidate': {
                'question': qtext,
                'category': f'xie_{qtype}',
                'factual_target': f'Static {qtype} sub-question coverage check',
                'dependency_reason': f'Xie et al. static decomposition ({qtype} sub-question).',
            },
            'scope_checks': {
                'answer': {
                    'status': ans_status,
                    'answer': span or f'Verdict: {j.get("judgment", ans_status_raw)}',
                    'reason': f'Xie answer judgment: {j.get("judgment", ans_status_raw)} (coverage={ans_status_raw}).',
                    'citations': [{'ref': 'answer', 'quote': span}] if span and span in (orig.get('original_rag_answer') or '') else [],
                },
                'retrieved': {
                    'status': ret_status,
                    'answer': ret_status_raw,
                    'reason': ret_reason,
                    'citations': [],
                },
            },
            'rag_trace': {'fresh_retrieval': False, 'source': 'main_b1_xie'},
            'verification_complete': True,
        })
    return {
        'query_id': entry['query_id'],
        'main_case_id': item.get('query_id'),
        'question': orig.get('question', item.get('question', '')),
        'rag_answer': orig.get('original_rag_answer', item.get('rag_answer', '')),
        'conversation_history': orig.get('conversation_history', []),
        'condition': 'b1',
        'source': 'main_b1_xie',
        'question_model': 'gpt-6-luna',
        'status': 'complete',
        'interview_complete': True,
        'answered_probe_count': len(turns),
        'max_questions': len(turns),
        'termination_reason': 'Static Xie et al. sub-question decomposition imported from main (B1_output/multi-turn).',
        'turns': turns,
    }


def load_main_b1_questions(
    selection: list[dict[str, Any]],
    inputs_by_id: dict[str, dict[str, Any]],
    git_ref: str = 'origin/main',
) -> dict[int, dict[str, Any]]:
    """Return {case_number: viewer_record} from B1_output/multi-turn/<RAG>/coverage_results.json."""
    by_method: dict[str, dict[str, dict[str, Any]]] = {}
    results: dict[int, dict[str, Any]] = {}
    for number, entry in enumerate(selection, 1):
        method_file = METHOD_TO_FILE[entry['source_method']]
        if method_file not in by_method:
            rows = _read_json_or_git(
                f'B1_output/multi-turn/{method_file}/coverage_results.json',
                git_ref=git_ref,
            )
            by_method[method_file] = {row['query_id']: row for row in rows if isinstance(row, dict) and row.get('query_id')}
        pool = by_method[method_file]
        mid = main_case_id(entry['query_id'])
        item = pool.get(entry['query_id']) or pool.get(mid)
        if item is None:
            continue
        results[number] = _b1_record_from_xie(entry, inputs_by_id.get(entry['query_id'], {}), item)
    return results


_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}


def load_cached_main_baselines(
    selection: list[dict[str, Any]],
    inputs_by_id: dict[str, dict[str, Any]],
    *,
    git_ref: str = 'origin/main',
) -> dict[str, dict[int, dict[str, Any]]]:
    """Process-cached loader for friend's main B0 MESEC, B1 Xie questions, and B1 MESEC."""
    key = tuple(entry['query_id'] for entry in selection)
    if key not in _CACHE:
        try:
            b0 = load_main_b0_classifications(selection, git_ref=git_ref)
        except Exception:
            b0 = {}
        try:
            b1_cls = load_main_b1_classifications(selection, git_ref=git_ref)
        except Exception:
            b1_cls = {}
        try:
            b1_qs = load_main_b1_questions(selection, inputs_by_id, git_ref=git_ref)
        except Exception:
            b1_qs = {}
        _CACHE[key] = {'b0': b0, 'b1_cls': b1_cls, 'b1_qs': b1_qs}
    return _CACHE[key]


def populate_main_baselines(target_dir: Path, *, git_ref: str = 'origin/main', overwrite_b1: bool = True) -> dict[str, int]:
    """Write friend's B0 MESEC + B1 Xie questions & B1 MESEC into a Native16 run folder."""
    target = Path(target_dir).resolve()
    selection = json.loads((target / 'selection.json').read_text(encoding='utf-8'))['selection']
    inputs = json.loads((target / 'inputs.json').read_text(encoding='utf-8'))
    inputs_by_id = {row['query_id']: row for row in inputs}

    b0_cls = load_main_b0_classifications(selection, git_ref=git_ref)
    b1_cls = load_main_b1_classifications(selection, git_ref=git_ref)
    b1_qs = load_main_b1_questions(selection, inputs_by_id, git_ref=git_ref)

    for number, payload in b0_cls.items():
        out = target / 'cases' / f'case_{number:03d}' / 'classification_result_b0.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, payload)

    for number, payload in b1_cls.items():
        out = target / 'arms' / 'b1' / 'cases' / f'case_{number:03d}' / 'classification_result.json'
        if overwrite_b1 or not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            write_json(out, payload)

    for number, record in b1_qs.items():
        out = target / 'arms' / 'b1' / 'cases' / f'case_{number:03d}' / 'diagnostic_results.json'
        if overwrite_b1 or not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            write_json(out, [record])

    # Update manifest and completion metadata so the viewer recognizes main B0/B1 cleanly.
    manifest_path = target / 'experiment_manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        manifest = {'arms': ['b1', 'b2'], 'active_codes': [f'E{i}' for i in range(4, 17)], 'primary_alignment_exclusion': [15]}
    manifest.update(
        classifier_engine='mesec',
        matched_baseline=True,
        b0_source='main (Failure_output/B0/multi-turn, MESEC)',
        b1_source='main (B1_output/multi-turn Xie questions + Failure_output/B1/multi-turn MESEC)',
    )
    write_json(manifest_path, manifest)

    counts = {
        'b0': sum((target / 'cases' / f'case_{i:03d}' / 'classification_result_b0.json').is_file() for i in range(1, len(selection) + 1)),
        'b1': sum((target / 'arms' / 'b1' / 'cases' / f'case_{i:03d}' / 'classification_result.json').is_file() for i in range(1, len(selection) + 1)),
        'b2': sum((target / 'arms' / 'b2' / 'cases' / f'case_{i:03d}' / 'classification_result.json').is_file() for i in range(1, len(selection) + 1)),
    }
    comp_path = target / 'completion.json'
    comp = json.loads(comp_path.read_text(encoding='utf-8')) if comp_path.is_file() else {}
    comp.update(
        classifier_engine='mesec',
        completed_by_condition=counts,
        completed_jobs=sum(counts.values()),
        total_jobs=len(selection) * 3,
        status='complete' if all(v == len(selection) for v in counts.values()) else 'awaiting_b2',
    )
    write_json(comp_path, comp)
    return {'b0': len(b0_cls), 'b1_cls': len(b1_cls), 'b1_questions': len(b1_qs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True, help='Native16 run folder to populate with main B0 & B1.')
    parser.add_argument('--git-ref', default='origin/main', help='Git ref fallback for Failure_output/B1 when not checked out.')
    args = parser.parse_args()
    summary = populate_main_baselines(args.target, git_ref=args.git_ref)
    print(f'Imported main baselines into {args.target}: {summary}', flush=True)


if __name__ == '__main__':
    main()
