"""Prepare blinded human-review packets from existing targets; no scoring or model calls."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

from ..data.case_io import write_json
from ..data.multiturn import load_mtrag_cases
from ..taxonomy.labels import DEFINITIONS


def prepare(input_path, output, case_ids, history_evidence=None):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new review directory; historical results are never overwritten')
    cases = load_mtrag_cases(input_path, limit=None, case_ids=case_ids, history_evidence=history_evidence)
    random.Random(20261125).shuffle(cases)
    packets, key = [], {}
    fields = ('original_question', 'original_rag_answer', 'gold_answer', 'conversation_history',
              'generation_history', 'retrieved_candidates', 'generation_context', 'source_documents',
              'indexed_chunks', 'historical_evidence', 'trace_status')
    for number, case in enumerate(cases, 1):
        ident = f'review_{number:03d}'
        key[ident] = case['case_id']
        packets.append({'review_id': ident, 'input': {k: copy.deepcopy(case.get(k)) for k in fields},
            'history_exposure': {'policy': case['history_evidence']['policy'],
                'messages': copy.deepcopy(case['history_evidence']['messages']),
                'counts': copy.deepcopy(case['history_evidence']['counts'])},
            'annotation': {'reviewer': None, 'context_status': None, 'resolved_information_need': None,
                'factual_claims': [], 'optional_details': [],
                'checks': {f'E{i}': {'status': None, 'reason': None, 'evidence': [], 'uncertainty': None} for i in range(1, 17)}}})
    write_json(output / 'blinded_packets.json', packets)
    write_json(output / 'unblinding_key.json', key)
    write_json(output / 'instructions.json', {
        'definitions': DEFINITIONS,
        'scope': 'Review only the designated target answer. Never classify previous/future turns or select a primary cause.',
        'history': 'Full dialogue may resolve references. Only verified exposed history is generator input; availability does not verify world facts.',
        'evidence': 'Keep current retrieval, selected passages, history, and reference/index evidence separate. Exact citations and semantic support are both required.',
        'unknowns': 'Use unknown when required evidence is unavailable. Optional reference detail is not automatically a required answer component.',
        'blinding': 'No previous machine labels, source maps, explanations, or judge scores are supplied. Keep the unblinding key separate until annotation is complete.',
        'semantic_accuracy': 'These blank packets are preparation for independent review, not new accuracy annotations.'})
    manifest = {'case_count': len(cases), 'inference_performed': False, 'selection_rerun': False,
        'input_sha256': hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        'independent_annotations_added': 0, 'predicted_labels_in_packets': False}
    write_json(output / 'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-ids', nargs='+', required=True)
    parser.add_argument('--history-evidence', type=Path)
    args = parser.parse_args(argv)
    sidecar = json.loads(args.history_evidence.read_text()) if args.history_evidence else None
    print(json.dumps(prepare(args.input, args.output, args.case_ids, sidecar)))


if __name__ == '__main__':
    main()
