"""B0 / B0+B1 / B0+B2 for MESEC (multi-turn): same classifier, only the extra evidence changes.

The single-turn conditions go through the condition classifier
(question_generation_workflow/b2_dynamic_method/integration/unified_classification.py). For mtRAG the same evidence block
is added to MESEC, with the SAME text: ADVISORY_MARKER + ADVISORY_RULES + render_diagnostics() from that module,
on the same stages (fact trace, retrieval, generation claim / coverage checks). Nothing else changes:
  - B0: no package -> MESEC exactly as run.py runs it (no wrapper at all, prompts byte-identical).
  - B1 / B2: a turn with a package gets the advisory block appended to the eligible prompts; a turn without one
    is classified exactly like B0.
  - Information-need resolution, E9, fact map, answer-source mapping and finalize.py are not given the block.
Packages: one JSON file {case_id: packet} or a folder of <case_id>.json files (case_id URL-quoted). Packet fields:
  B1 = subquestions, xie_coverage;  B2 = subquestions, probe_observations, dynamic_diagnostic_state,
  diagnostic_review_findings (+ optional xie_coverage as PART A), checked with B2_SCHEMA (at most 6 questions).
Gold-free check: a packet may not contain gold/reference/label fields.

  python -m error_classification.ESEC.multi_turn.run --condition B1 --condition-evidence <file or folder> \
      --input Failure_data/<RAG>.jsonl --history-evidence ... --output <new folder> [--execute]
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import quote

from error_classification.ESEC.multi_turn import evidence_use

ROOT = Path(__file__).resolve().parents[3]
POLICY = 'mesec_condition_evidence_v1'
CONDITIONS = ('B0', 'B1', 'B2')
FORBIDDEN_KEYS = {'gold_answer', 'gold_answers', 'reference_answer', 'reference_answers', 'gold_documents',
                  'gold_supporting_excerpt_matches', 'indexed_reference_chunks', 'failure_labels', 'labels',
                  'human_labels', 'final_labels', 'error_category', 'error_stage', 'annotations'}


def _adapter():
    path = str(ROOT / 'question_generation_workflow/b2_dynamic_method')
    if path not in sys.path:
        sys.path.insert(0, path)
    from integration import condition_evidence, unified_classification
    return unified_classification, condition_evidence


def _keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


def check_packet(packet, condition):
    """Raise ValueError when a packet is not allowed for this condition."""
    _, C = _adapter()
    if not isinstance(packet, dict) or not packet:
        raise ValueError('packet must be a non-empty object')
    extra = set(packet) - C.ALLOWED[condition]
    if extra:
        raise ValueError(f'fields not allowed in {condition}: {sorted(extra)}')
    leaked = FORBIDDEN_KEYS & set(_keys(packet))
    if leaked:
        raise ValueError(f'gold/label fields in packet: {sorted(leaked)}')
    if condition == 'B2':
        C.b2_package(packet)          # B2_SCHEMA, question log, at most MAX_DIAGNOSTIC_QUESTIONS


def load_packages(path, condition):
    """{case_id: packet}. Validates every packet."""
    if condition not in CONDITIONS or condition == 'B0':
        raise ValueError('packages are only for B1 or B2')
    path = Path(path)
    if path.is_dir():
        packets = {}
        for f in sorted(path.glob('*.json')):
            from urllib.parse import unquote
            packets[unquote(f.stem)] = json.loads(f.read_text(encoding='utf-8'))
    else:
        packets = json.loads(path.read_text(encoding='utf-8'))
    for cid, packet in packets.items():
        try:
            check_packet(packet, condition)
        except Exception as error:
            raise ValueError(f'{cid}: {error}') from None
    return packets


def packet_file_name(case_id):
    return quote(case_id, safe='') + '.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def render(stage, prompt, diagnostics):
    """The prompt the classifier sees under a condition (same text as the single-turn condition classifier)."""
    U, _ = _adapter()
    if not stage.startswith(U.DIAGNOSTIC_STAGES):
        return prompt
    if diagnostics and any(diagnostics.values()):
        if EVIDENCE['on']:     # default: new heading + rules, same evidence JSON (evidence_use.py); old text with --old-evidence-prompt
            return prompt + evidence_use.block(STATE['condition']) + U.render_diagnostics(diagnostics)
        return prompt + U.ADVISORY_MARKER + U.ADVISORY_RULES + U.render_diagnostics(diagnostics)
    return prompt


class AdvisoryRunner:
    """Wraps the MESEC runner for one turn: appends the advisory block to eligible prompts; no extra calls."""
    def __init__(self, delegate, diagnostics, condition):
        object.__setattr__(self, '_delegate', delegate)
        object.__setattr__(self, '_diagnostics', deepcopy(diagnostics))
        tag = dict(policy=POLICY, condition=condition, evidence_sha256=digest(diagnostics))
        if EVIDENCE['on']:
            tag.update(evidence_use=evidence_use.POLICY)
        object.__setattr__(self, '_tag', tag)
        object.__setattr__(self, 'prompt_audit', [])

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def __setattr__(self, name, value):
        if name.startswith('_') or name == 'prompt_audit':
            object.__setattr__(self, name, value)
        else:
            setattr(self._delegate, name, value)

    def ask_json(self, **request):
        rendered = render(request['stage'], request['prompt'], self._diagnostics)
        self.prompt_audit.append(dict(stage=request['stage'], changed=rendered != request['prompt'],
                                      added_chars=len(rendered) - len(request['prompt'])))
        return self._delegate.ask_json(**dict(request, prompt=rendered))

    def request_hash(self, **request):
        # Every key computed through the wrapper (incl. per-claim checkpoints) carries the condition evidence.
        rendered = render(request['stage'], request['prompt'], self._diagnostics)
        native = self._delegate.request_hash(**dict(request, prompt=rendered))
        return digest(dict(native=native, **self._tag))


STATE = {'condition': 'B0', 'packages': {}, 'source': None}
EVIDENCE = {'on': True}    # new evidence-use wording is the default since 2026-12-19; --old-evidence-prompt sets False


def configure(condition, evidence_path=None):
    if condition not in CONDITIONS:
        raise ValueError(f'--condition must be one of {CONDITIONS}')
    if condition == 'B0':
        if evidence_path:
            raise ValueError('B0 takes no --condition-evidence')
        STATE.update(condition='B0', packages={}, source=None)
        return STATE
    if not evidence_path:
        raise ValueError(f'{condition} needs --condition-evidence')
    STATE.update(condition=condition, packages=load_packages(evidence_path, condition), source=str(evidence_path))
    return STATE


def wrap_for_case(runner, case_id, case=None):
    """The runner a turn is classified with: unchanged for B0 or a turn without a packet."""
    packet = STATE['packages'].get(case_id)
    return runner if not packet else AdvisoryRunner(runner, packet, STATE['condition'])


def manifest():
    packets = STATE['packages']
    return dict(policy=POLICY, condition=STATE['condition'], evidence_source=STATE['source'],
                turns_with_evidence=len(packets), evidence_sha256=digest(packets) if packets else None,
                **(dict(evidence_use=evidence_use.POLICY) if EVIDENCE['on'] else {}))
