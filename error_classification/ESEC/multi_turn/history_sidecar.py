"""Offline: history-exposure sidecar for a Failure_data file (Raptor, HippoRag, Vector). No model calls.

2026-12-08 export (Raptor.jsonl): each row records `generation_history`, the messages the
generator actually got. When present (and equal to `history`), the proof says so (RECORDED).
Older rows without it fall back to the teammate attestation below.

Basis: the teammate who ran Raptor confirmed (via the user, 2026-12-07) that the
generator received the full prior conversation, user questions AND assistant
answers. The original wire messages were not saved, so this is an attested
reconstruction, not a recorded-hash proof; `source` says so explicitly.
The frozen classifier code is not changed; this only writes an input sidecar.
"""
import argparse
import json
from pathlib import Path

from error_classification.evidence_staged_method.evidence.history_evidence import (
    POLICY, digest, target_fingerprint)

ATTESTATION = {
    'kind': 'teammate_attestation_full_history',
    'statement': 'Generator received all prior user questions and assistant answers (confirmed by the Raptor runner, relayed by the user, 2026-12-07).',
    'recorded_wire_messages': False,
    'system_prompt_known': False,
}


RECORDED = {
    'kind': 'recorded_generation_history_field',
    'statement': 'Prior messages copied from the row field generation_history (2026-12-08 Failure_data export).',
    'recorded_wire_messages': True,
    'system_prompt_known': False,
}


def read_rows(path):
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def proof(row):
    history = row.get('history') or []
    messages = [dict(role=m['role'], content=m['content']) for m in history]
    source = ATTESTATION
    if 'generation_history' in row:
        if row['generation_history'] != messages:
            raise ValueError(f"{row['case_id']}: generation_history differs from history; check before use")
        source = RECORDED
    messages.append({'role': 'user', 'content': row['question']})
    return {'kind': 'recorded_chat_messages', 'target_fingerprint': target_fingerprint(row),
            'messages': messages, 'recorded_messages_sha256': digest(messages),
            'history_indices': list(range(len(history))), 'source': source}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        ap.error('refusing to overwrite')
    rows = read_rows(a.input)
    cases = {r['case_id']: {'generator_history_evidence': proof(r)} for r in rows}
    kinds = sorted({c['generator_history_evidence']['source']['kind'] for c in cases.values()})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({'policy': POLICY, 'source_attestation': ATTESTATION if kinds == [ATTESTATION['kind']] else RECORDED,
                                    'input': str(a.input), 'cases': cases},
                                   ensure_ascii=False, indent=2))
    print(f'wrote {len(cases)} cases -> {a.output}')


if __name__ == '__main__':
    main()
