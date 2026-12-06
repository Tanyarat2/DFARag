# Annotation Markdown libraries

These pinned browser builds are embedded into annotation HTML by
`make_annotation.py`, so live and exported pages need no CDN at runtime.

| Library | Version | Distribution URL | SHA-256 |
| --- | --- | --- | --- |
| Marked | 18.4.0 | https://cdn.jsdelivr.net/npm/marked@18.4.0/lib/marked.umd.js | ab94b9fb8f0be18b3f0e3e25982653014149e36edde6a16367e327f10e273bdc |
| DOMPurify | 3.5.1 | https://raw.githubusercontent.com/cure53/DOMPurify/3.5.1/dist/purify.min.js | a13be6d8a4a810f42894a3112b219d642e403146100afee22d923a0ae9476d64 |

Upstream projects: https://github.com/markedjs/marked and
https://github.com/cure53/DOMPurify. Their licenses are included in this folder.
Marked output is sanitized with DOMPurify before rendering. Only the RAG answer
uses Markdown; stored answers, annotations and evidence passage text are unchanged.
