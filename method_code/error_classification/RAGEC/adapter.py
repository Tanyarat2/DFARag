"""The ORIGINAL RAGEC failure classifier from the paper repo, run on one Dragon Ball case at a time.

Paper: "Classifying and Addressing the Diversity of Errors in Retrieval-Augmented Generation Systems"
(layer6ai). Code: rag/dragonball_rag/autoeval/errorclassification/ (unchanged; imported, not copied).

The repo runs RAGEC inside its pipeline from saved artifacts. This wrapper feeds the same inputs from a dataset
row and calls the repo's own classes/methods/prompts/parsers. The step order and rules mirror their _run methods:
  1. GroundTruthChunks: for each gold document, ask 10 rounds which of its chunks are relevant; a chunk's score is
     (times selected) / 10, and chunks scoring > 0.8 are gold chunks.
  2. ConceptValidator: extract concepts from the query, then check which gold chunks contain each concept.
  3. RuleBasedErrorClassification: Python rules pick the stage (gold chunks in reranked top-5 > 50% -> Generation;
     some dropped by reranking -> Reranking; concept coverage < 0.8 -> Chunking; else Retrieval; no gold chunks ->
     Generation); then 10 rounds of the stage prompt, each answering one category name.

Differences from the repo, all recorded in each result:
  - Model: every call uses the configured model (luna). The repo's defaults are gpt-4o-mini, and its per-concept
    containment calls never pass the configured model, so they would always use gpt-4o-mini.
  - Inputs: the RAG answer is rag_answer_final (the answer the human label refers to); every case is treated as an
    incorrect answer (all Dragon Ball rows are annotated failures), instead of the repo's LLM-judge filter.
  - Final label: the repo saves the 10 replies without combining them. Here: majority vote over replies that name
    exactly one category of the suggested stage; a tie or no valid reply gives no main failure.
  - Calls go through one spending guard; the repo's 3-attempt retry is kept.
"""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT / 'rag/dragonball_rag'
if str(RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_ROOT))

from autoeval.errorclassification import ground_truth_chunks as GT          # noqa: E402
from autoeval.errorclassification import conceptvalidator as CV             # noqa: E402
from autoeval.errorclassification import rulebased_error_classification as RB  # noqa: E402
from autoeval.errorclassification.error_categories import ERROR_CATEGORIES, RagFailureStage  # noqa: E402
from autoeval.errorclassification.error_prompts import PromptInputOutput, MultiStagePromptConstructor  # noqa: E402

NUM_ROUNDS = 10
RERANK_TOPK = 5
THRESHOLDS = dict(concept_covered=0.8, rerank_covered=0.5, ground_truth_chunk=0.8)
# E-codes follow the repo's ERROR_CATEGORIES order (E1 Overchunking ... E16 Numerical Error); NA is excluded.
CODE = {c.name: f'E{i}' for i, c in enumerate([c for c in ERROR_CATEGORIES if c.name != 'NA'], 1)}
_corpus = None


def corpus_chunks():
    """The Dragon Ball RAG's own chunked corpus (128-word chunks, 25 overlap), loaded without any model."""
    global _corpus
    if _corpus is None:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        import baseconfig  # noqa: F401  registers the structured config
        from base.artifact import DocumentDatasetArtifact
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'conf/rag/dragonball')):
            cfg = compose(config_name='config-dragonball')
        config = OmegaConf.to_object(cfg.rag)
        config.data.corpus_path = RAG_ROOT / config.data.corpus_path
        config.data.query_path = RAG_ROOT / config.data.query_path
        art = DocumentDatasetArtifact.from_config(config)
        art.load()
        _corpus = list(art.artifact.chunks)
    return _corpus


class Caller:
    """Replaces autoeval.errorclassification.utils.openai_call: same arguments and 3-attempt retry, but a fixed
    model, one spending guard and a log of every call. `complete(messages, max_tokens)` must return
    (text, usage_dict_or_None)."""
    def __init__(self, complete, guard=None, model='luna'):
        self.complete, self.guard, self.model, self.log = complete, guard, model, []

    def __call__(self, client, messages, max_tokens=1024, model_name=None):
        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]
        last = None
        for attempt in range(3):
            if self.guard is not None:
                self.guard.before_request()
            try:
                text, usage = self.complete(messages, max_tokens)
                if self.guard is not None:
                    self.guard.observe(None, usage)
                self.log.append(dict(requested_model=model_name, used_model=self.model, max_tokens=max_tokens,
                                     attempt=attempt + 1, usage=usage, ok=True))
                return text or ''
            except Exception as error:
                if self.guard is not None and type(error).__name__ == 'SpendingError':
                    raise
                last = error
                self.log.append(dict(requested_model=model_name, used_model=self.model, attempt=attempt + 1,
                                     ok=False, error=type(error).__name__))
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise last


def instances(caller):
    """The repo's classes, created without their pipeline constructor (no artifacts, no OpenAI() client)."""
    gt = GT.GroundTruthChunks.__new__(GT.GroundTruthChunks)
    gt.model_name, gt.num_rounds, gt.client = caller.model, NUM_ROUNDS, None
    cv = CV.ConceptValidator.__new__(CV.ConceptValidator)
    cv.openai_model_name, cv.ground_truth_threshold, cv.client, cv.llm_call_func = caller.model, THRESHOLDS['ground_truth_chunk'], None, caller
    rb = RB.RuleBasedErrorClassification.__new__(RB.RuleBasedErrorClassification)
    rb.num_rounds, rb.rerank_topk, rb.model_name, rb.client, rb.llm_call_func = NUM_ROUNDS, RERANK_TOPK, caller.model, None, caller
    rb.prompt_constructor = MultiStagePromptConstructor(reranked_top_k=RERANK_TOPK)
    rb.concept_covered_threshold = THRESHOLDS['concept_covered']
    rb.rerank_covered_threshold = THRESHOLDS['rerank_covered']
    rb.ground_truth_chunk_threshold = THRESHOLDS['ground_truth_chunk']
    return gt, cv, rb


def parse_category(text, stage):
    """The single category name of the suggested stage that the reply states, or None."""
    allowed = [c for c in ERROR_CATEGORIES if c.stage == stage]
    found = [c for c in allowed if c.name.lower() in (text or '').lower()]
    # Keep only names not contained in another found name (e.g. none overlap in the repo list, kept for safety).
    found = [c for c in found if not any(c is not o and c.name.lower() in o.name.lower() for o in found)]
    return found[0] if len(found) == 1 else None


def classify(row, caller):
    """Run the original RAGEC steps for one dataset row. Returns a result dict with every intermediate."""
    gt, cv, rb = instances(caller)
    GT.openai_call = caller   # GroundTruthChunks._run calls the module-level name; patched for completeness
    chunks = corpus_chunks()
    by_id = {c['chunk_id']: c for c in chunks}
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(str(c['doc_id']), []).append(c)   # dataset gold doc_ids are strings

    query, query_id = row['question'], str(row['query_id'])
    ground_truth = row['answer']
    ground_truth_docs = [str(d['doc_id']) for d in row['gold_documents']]
    search_chunk_ids = [c['chunk_id'] for c in row['retrieved']]
    order = row['rerank_order']
    reranked_chunk_ids = [search_chunk_ids[order[j]] for j in range(RERANK_TOPK)]
    assert reranked_chunk_ids == [c['chunk_id'] for c in row['reranked']], 'rerank order does not reproduce reranked top-5'

    # 1. GroundTruthChunks (mirrors GroundTruthChunks._run)
    responses = []
    for doc_id in ground_truth_docs:
        doc_chunks = {c['chunk_id']: c['text'] for c in by_doc.get(doc_id, [])}
        prompt = gt.get_prompt(query, ground_truth, doc_chunks)
        for _ in range(gt.num_rounds):
            responses.extend(GT.GroundTruthChunks._parse_response(caller(gt.client, prompt, max_tokens=4096, model_name=gt.model_name)))
    count_dict = dict(zip(*np.unique(responses, return_counts=True))) if responses else {}
    gt_scores = {str(k): float(v / gt.num_rounds) for k, v in count_dict.items()}

    # 2. ConceptValidator (mirrors ConceptValidator._run)
    gt_ids = [k for k, v in gt_scores.items() if v > cv.ground_truth_threshold and k != '_0']
    gt_dic = {k: by_id[k]['text'] for k in gt_ids if k in by_id}
    concepts, validated = [], None
    if gt_dic:
        concepts = cv.parse_concept(cv.extract_concept(query))
        validated = cv.get_valid_context(concepts, gt_dic)
        validated['query_id'] = int(query_id)

    # 3. RuleBasedErrorClassification (mirrors RuleBasedErrorClassification._run)
    ground_truth_chunk_ids = [k for k, v in gt_scores.items() if v > rb.ground_truth_chunk_threshold]
    ground_truth_chunk_ids = [k for k in ground_truth_chunk_ids if k != '_0' and k in by_id]
    rerank_contain = [c for c in reranked_chunk_ids if c in ground_truth_chunk_ids]
    exclude = [c for c in search_chunk_ids if c not in reranked_chunk_ids]
    exclude_contain = [c for c in exclude if c in ground_truth_chunk_ids]
    concept_coverage = None
    if len(ground_truth_chunk_ids) == 0:
        stage = RagFailureStage.ANSWER_GENERATION
    elif len(rerank_contain) / len(ground_truth_chunk_ids) > rb.rerank_covered_threshold:
        stage = RagFailureStage.ANSWER_GENERATION
    elif len(exclude_contain) / len(ground_truth_chunk_ids) > 0:
        stage = RagFailureStage.RERANKING_FAILURES
    else:
        valid = validated[validated['query_id'] == int(query_id)] if validated is not None else None
        if valid is None or valid.empty:
            concept_coverage = 0.0
        else:
            pivot = valid.drop('query_id', axis=1).pivot_table(columns='concept', index='Chunk ID', values='match',
                                                               aggfunc='any', fill_value=False)
            concept_coverage = float(np.mean(np.any(pivot, axis=0)))
        stage = (RagFailureStage.DOCUMENT_PREPROCESSING if concept_coverage < rb.concept_covered_threshold
                 else RagFailureStage.RETRIEVAL_FAILURES)

    relevant_ids = set(search_chunk_ids + ground_truth_chunk_ids)
    relevant_chunks = {cid: by_id[cid]['text'] for cid in relevant_ids}
    input_dict = {PromptInputOutput.QUERY: query, PromptInputOutput.RELEVANT_CHUNKS: relevant_chunks,
                  PromptInputOutput.SEARCH_CHUNK_IDS: search_chunk_ids, PromptInputOutput.RERANKED_CHUNK_IDS: reranked_chunk_ids,
                  PromptInputOutput.RAG_ANSWER: row['rag_answer_final'], PromptInputOutput.GROUND_TRUTH: ground_truth,
                  PromptInputOutput.GROUND_TRUTH_DOC_IDS: ground_truth_docs,
                  PromptInputOutput.GROUND_TRUTH_CHUNK_IDS: ground_truth_chunk_ids, PromptInputOutput.SUGGESTED_STAGE: stage}
    replies = []
    for _ in range(rb.num_rounds):
        messages = rb.prompt_constructor.construct_prompt(input_dict)
        replies.append(rb.llm_call_func(rb.client, messages, max_tokens=10240, model_name=rb.model_name))

    parsed = [parse_category(r, stage) for r in replies]
    votes = Counter(CODE[c.name] for c in parsed if c is not None)
    top = max(votes.values()) if votes else 0
    winners = [k for k, v in votes.items() if v == top]
    primary = winners[0] if len(winners) == 1 else None
    return dict(primary_failure=primary, detected_failures=[primary] if primary else [],
                status='majority' if primary else ('tied' if len(winners) > 1 else 'no_valid_reply'),
                suggested_stage=str(stage), votes=dict(votes), valid_replies=sum(c is not None for c in parsed),
                ground_truth_chunk_scores=gt_scores, ground_truth_chunk_ids=ground_truth_chunk_ids,
                concepts=concepts, concept_coverage=concept_coverage,
                rerank_contain=rerank_contain, exclude_contain=exclude_contain, replies=replies,
                differences_from_repo=['all calls use the configured model', 'rag_answer_final as the RAG answer',
                                       'every case treated as incorrect (no LLM-judge filter)',
                                       'majority vote over the 10 replies (not implemented in the repo)'])
