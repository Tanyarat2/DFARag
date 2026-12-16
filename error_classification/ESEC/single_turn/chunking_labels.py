"""E1 / E2 / E3 for single-turn ESEC (Dragon Ball): a code-only step AFTER the engine. No LLM, engine files untouched.

Definitions: Leung et al., EACL 2026. The rules are ours. Multi-turn is not covered (mtRAG has no full documents).

E1 vs E3   The engine's anchor rule (evidence/chunking_anchor.py) finds answer chunks that retrieval missed because
           they no longer name the entity the question asks about. That rule calls every such case E1. Here:
             E3 Context Mismatch  one chunk still holds the whole evidence of the document; only the link to the
                                  entity was cut away ("contextual links separated from the information").
             E1 Overchunking      no single chunk holds the whole evidence: the answer itself is in pieces.
           With several fired documents, E3 needs every one of them to be whole.
E2         Underchunking: the chunk was too large. Counterfactual test with the RAG's own embedding model: re-cut the
           corpus into 64-word windows (original 128), keep top 8. E2 when a gold excerpt that sits whole in one
           original chunk was missed by the original top 8 but is found by the 64-word top 8. Never with E1/E3,
           never the main label (it is added to the label list only).
Reads question, gold documents/excerpts, chunks, retrieved ids. Human labels are read only by `score`.
Disclosure: the E1/E3 split was written after reading the human E1/E3 cases of this same dataset, and the strict E2
variant (top 8 windows, not 16) was chosen after seeing how often each variant fires per human label.

  PY=.venvs/ragchecker-official/bin/python
  HF_HUB_OFFLINE=1 $PY -B -m error_classification.ESEC.single_turn.chunking_labels recut --output <recut.json>   # GPU, free
  $PY -B -m error_classification.ESEC.single_turn.chunking_labels apply --recut <recut.json> --output <new folder>
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# engine output BEFORE this step; the published files in b0|b1|b2/single_turn/ already include it (publish_chunking_labels.py)
PREDICTIONS = ROOT / 'result/error_classification_other/before_chunking_labels/b0/single_turn/error_classification_DragonBall.json'
POLICY = 'sesec_chunking_labels_v1'
CHUNK, OVERLAP, WINDOW, WINDOW_OVERLAP, TOP_K = 128, 25, 64, 12, 8


def whole_evidence(case, doc_id):
    """True when one chunk of this document holds every located gold excerpt of the document in full."""
    full_sets = []
    for match in case.get('gold_supporting_excerpt_matches') or []:
        occurrences = [o for dm in match.get('document_matches') or [] if str(dm.get('doc_id')) == str(doc_id)
                       for o in dm.get('occurrences') or []]
        if occurrences:
            full_sets.append({str(c) for o in occurrences for c in o.get('full_excerpt_chunk_ids') or []})
    return bool(full_sets) and bool(set.intersection(*full_sets))


def anchor_label(case, documents):
    """E1, E3 or None from the anchor rule's document records."""
    fired = [d['doc_id'] for d in documents if d.get('status') == 'failure']
    if not fired:
        return None
    return 'E3' if all(whole_evidence(case, d) for d in fired) else 'E1'


def windows(words, size=WINDOW, overlap=WINDOW_OVERLAP):
    step = size - overlap
    return [(s, min(s + size, len(words))) for s in range(0, max(1, len(words) - overlap), step)]


def e2_evidence(case, found_windows):
    """Gold excerpts missed whole by the original top 8 but inside a re-cut window found in the top 8."""
    retrieved = {str(c['chunk_id']) for c in case.get('retrieved_candidates') or []}
    out = []
    for match in case.get('gold_supporting_excerpt_matches') or []:
        for dm in match.get('document_matches') or []:
            for o in dm.get('occurrences') or []:
                full = {str(c) for c in o.get('full_excerpt_chunk_ids') or []}
                if not full or full & retrieved:
                    continue
                lo, hi = min(s['word_start'] for s in o['spans']), max(s['word_end'] for s in o['spans'])
                out += [dict(doc_id=str(dm['doc_id']), chunk_ids=sorted(full), window=[a, b], excerpt=match.get('text'))
                        for d, a, b in found_windows if d == str(dm['doc_id']) and a <= lo and hi <= b]
    return out


def apply_labels(labels, main, anchor, e2):
    """New (labels, main). Only E1 -> E3 can change the main label; E2 is only added to the list."""
    labels = list(labels)
    if anchor == 'E3' and 'E1' in labels:
        labels = ['E3' if x == 'E1' else x for x in labels]
        main = 'E3' if main == 'E1' else main
    if e2 and not {'E1', 'E3'} & set(labels):
        labels.append('E2')
    return sorted(set(labels), key=lambda x: int(x[1:])), main


def recut(output):
    import sys
    import numpy as np
    from error_classification.ESEC.single_turn.run import load_rows
    from rag import dragonball_rag_adapter as adapter
    sys.path.insert(0, str(adapter.RAG_ROOT))
    import clients.local_generate_client as gen
    import clients.local_rerank_client as rer
    rer.LocalRerankClient = gen.LocalGenerateClient = lambda *a, **k: None     # only the embedding model is needed
    rag = adapter.DragonballRAG()
    encode = lambda texts: rag.embedding.encode(texts, 64).float().cpu().numpy()
    by_doc = collections.defaultdict(list)
    for c in rag.chunks.chunks:
        by_doc[str(c['doc_id'])].append(c)
    texts, meta = [], []
    for doc, chunks in by_doc.items():
        words = []
        for n, c in enumerate(sorted(chunks, key=lambda c: int(c['para_id']))):
            words += c['text'].split()[OVERLAP if n else 0:]
        for a, b in windows(words):
            texts.append(' '.join(words[a:b])); meta.append([doc, a, b])
    rows = load_rows()
    questions = encode([r['question'] for r in rows.values()])
    ids = [str(c['chunk_id']) for c in rag.chunks.chunks]
    original, small = questions @ encode(rag.chunks.chunk_texts).T, questions @ encode(texts).T
    same = sum({str(c['chunk_id']) for c in r['retrieved']} == {ids[j] for j in np.argsort(-original[i])[:TOP_K]}
               for i, r in enumerate(rows.values()))
    if same != len(rows):
        raise RuntimeError(f'The retriever reproduces the saved top {TOP_K} on only {same}/{len(rows)} cases')
    found = {q: [meta[j] for j in np.argsort(-small[i])[:TOP_K]] for i, q in enumerate(rows)}
    output.write_text(json.dumps(dict(policy=POLICY, window_words=WINDOW, window_overlap=WINDOW_OVERLAP, top_k=TOP_K,
                                      windows=len(meta), saved_top8_reproduced=same, found=found), indent=1))


def main():
    from error_classification.ESEC.single_turn import run
    from error_classification.evidence_staged_method.evidence.chunking_anchor import assess_chunking_anchor
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['recut', 'apply'])
    ap.add_argument('--recut', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        ap.error('refusing to overwrite ' + str(a.output))
    if a.command == 'recut':
        return recut(a.output)
    found, saved, rows = json.loads(a.recut.read_text())['found'], json.loads(PREDICTIONS.read_text()), run.load_rows()
    before, after, human = {}, {}, {}
    for q, row in rows.items():
        case = run.build_case_input({k: v for k, v in row.items() if k not in run.HUMAN_FIELDS})
        anchor = anchor_label(case, assess_chunking_anchor(case)['documents'])
        e2 = e2_evidence(case, found[q])
        old = dict(primary_failure=saved[q]['primary_failure'], supported_failures=saved[q]['supported_failures'])
        labels, main_label = apply_labels(old['supported_failures'], old['primary_failure'], anchor, e2)
        before[q] = old
        after[q] = dict(primary_failure=main_label, supported_failures=labels, anchor_rule_label=anchor,
                        e2_evidence=e2 if 'E2' in labels else [], before=old)
        human[q] = run.code(row['error_category'])
    a.output.mkdir(parents=True)
    run.write(a.output / 'predictions.json', after)
    out = dict(policy=POLICY, before=run.score(before, human, 'supported_failures'), after=run.score(after, human, 'supported_failures'))
    fired = {c: [q for q in after if c in after[q]['supported_failures']] for c in ('E1', 'E2', 'E3')}
    out['listed'] = {c: dict(cases=len(v), by_human_label=dict(collections.Counter(human[q] for q in v))) for c, v in fired.items()}
    run.write(a.output / 'score.json', out)
    for k in ('before', 'after'):
        s = out[k]
        print(k, s['main_correct'], '/', s['cases'], 'macro-F1 %.3f' % s['macro_f1'], 'found', s['found_anywhere'],
              {c: s['per_label'][c] for c in ('E1', 'E2', 'E3') if c in s['per_label']})
    print(out['listed'])


if __name__ == '__main__':
    main()
