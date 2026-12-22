"""Step 2: the Dragon Ball RAG as B2 probe components (retrieve, rerank, render, generate, capture).

B2 asks the same Dragon Ball RAG new diagnostic questions in a fresh session. This splits the existing pipeline
(rag/dragonball_rag_adapter.py, conf/rag/dragonball/config-dragonball.yaml) into the
pieces integration/dynamic_probe.py RetrievalGenerationBackend expects. Nothing about the RAG is changed:
  retrieve  gte-large embedding + local vector search, top retrieve_topk (8)
  select    rank_zephyr reranker with the adapter's settings (1 pass), top rerank_topk (5)
  render    the generator's own create_prompt() -> the exact chat messages
  generate  the generator's own run_llm() on exactly those messages (greedy, 256 new tokens)
  capture   returns the selected passages as verified effective context only if the generator ran on the same
            messages (SHA-256 match) and every passage text appears in them.
Loading the models happens lazily on first use (GPU for embedding/generator; reranker on CPU with one GPU).
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_pipeline = None


def pipeline():
    global _pipeline
    if _pipeline is None:
        from rag.dragonball_rag_adapter import DragonballRAG
        _pipeline = DragonballRAG()
    return _pipeline


def messages_sha256(messages):
    return sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _record(chunk):
    chunk = dict(chunk)
    record = dict(id=str(chunk['chunk_id']), chunk_id=str(chunk['chunk_id']), text=chunk['text'])
    doc = chunk.get('doc_id', str(chunk['chunk_id']).rsplit('_', 1)[0])
    if doc is not None:
        record['doc_id'] = str(doc)
    return record


class Retriever:
    def retrieve(self, question, k):
        rag = pipeline()
        vectors = rag.embedding.encode([question], rag.config.embedding.batch_size).numpy()
        _, chunks, _ = rag.database.search(vectors, k)
        return [_record(c) for c in chunks[0].tolist()]


def select(question, retrieved, k):
    rag = pipeline()
    order = rag.reranker.rerank_batch(queries=[question], chunks=[[r['text'] for r in retrieved]],
                                      batch_size=rag.config.rerank.batch_size, num_passes=1, window_size=1000, step=1000)
    return [retrieved[i] for i in order[0][:k]]


def render(question, selected):
    return pipeline().generator.create_prompt(question, [dict(chunk_id=s['chunk_id'], text=s['text']) for s in selected])


class Generator:
    def __init__(self):
        self.last_metadata = {}

    def generate(self, messages):
        answer, _ = pipeline().generator.run_llm(messages)
        self.last_metadata = dict(wire_messages_sha256=messages_sha256(messages), usage={})
        return answer


def capture(messages, selected, generator):
    """Verified effective context, or None (then the context stays unverified/audit-only)."""
    if getattr(generator, 'last_metadata', {}).get('wire_messages_sha256') != messages_sha256(messages):
        return None
    content = '\n'.join(m['content'] for m in messages if m.get('role') == 'user')
    if not all(s['text'] in content for s in selected):
        return None
    return [dict(id=s['id'], text=s['text'], **({'doc_id': s['doc_id']} if 'doc_id' in s else {})) for s in selected]


# component() factories: {"factory": "module:function", "kwargs": {}}
def retriever():
    return Retriever()


def selector():
    return select


def generator():
    return Generator()


def renderer():
    return render


def capturer():
    return capture


def pipeline_sha256():
    """Pins the RAG code and configuration this backend executes."""
    files = ['rag/dragonball_rag_adapter.py', 'conf/rag/dragonball/config-dragonball.yaml',
             'rag/dragonball_rag/clients/local_generate_client.py', 'rag/dragonball_rag/clients/local_rerank_client.py',
             'rag/dragonball_rag/clients/local_embedding_client.py', 'rag/dragonball_rag/clients/local_numpy_client.py',
             'question_generation_workflow/b2_dynamic_method/development/dragonball_b2_small3_20261127/dragonball_probe.py']
    return sha256(json.dumps({f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files}, sort_keys=True).encode()).hexdigest()


def index_release():
    corpus = ROOT / 'rag/dragonball_rag/data/Dragonball/data/dragonball_corpus_en_processed.jsonl'
    return 'dragonball_corpus_en_processed:' + sha256(corpus.read_bytes()).hexdigest()[:16]
