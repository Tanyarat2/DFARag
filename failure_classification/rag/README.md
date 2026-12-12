# RAG adapter

The implementation moved to
[`../../Question_generation/B2/dragonball_rag_adapter.py`](../../Question_generation/B2/dragonball_rag_adapter.py).
The module here forwards to that implementation for compatibility. Include or
install `Question_generation/` to use it.

It loads the separate `rag-error-classification` project lazily and requires that
project's corpus, configuration and runtime dependencies. Importing the adapter
does not start inference. For another backend, pass a custom adapter to
`python -m Question_generation.B2 --rag-adapter module:ask_rag`.
