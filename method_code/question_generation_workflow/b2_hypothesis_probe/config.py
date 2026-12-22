"""Every tunable constant of B2-H in one place, with where it comes from (2026-12-06).
method.py, prompts.py and the offline tools read these; no other file sets a number of its own.
"""

# --- question budget and stopping -----------------------------------------------------------------------------
MAX_QUESTIONS = 6            # shared team limit: at most 6 follow-up questions per case (CLAUDE.md section 1)
UNCERTAIN = (0.15, 0.85)     # a label is "still uncertain" inside this band; none left -> stop. Our design choice
                             # (B2_method_with_references.md), not from a paper.
MIN_EIG = 0.02               # stop when the best expected information gain (bits) is below this. Our design choice.
CLIP = (0.01, 0.99)          # every probability is clipped to this range, so entropies and the derived
                             # if_not_found stay finite. Our design choice.
DEFAULT_PROB = 0.5           # prior of a label the hypotheses call leaves out (maximum uncertainty).

# --- hypotheses -----------------------------------------------------------------------------------------------
MAX_REQUIREMENTS = 5         # requirements of the question (prompt limit; same range as pair probe v7/v8 parts)
MAX_CLAIMS = 6               # atomic claims of the answer (prompt limit)

# --- candidates -----------------------------------------------------------------------------------------------
N_CANDIDATES = 5             # candidates asked for per candidates call (r1 asked for 5-8; cut to 5 for cost, 2026-12-06).
                             # Code keeps at most this many from a reply.
MAX_QUESTION_WORDS = 25      # a candidate question is at most this many words (prompt rule)
MIN_QUESTION_WORDS = 4       # fewer words -> rejected as trivial (filter)
PRESUPPOSE_SPAN = 6          # a question that copies this many consecutive words of the original answer presupposes
                             # it -> rejected (filter; presupposition-free questions, Dipta & Ferraro 2025 [16])
ROUGE_L_MAX = 0.7            # layer-2 repeat filter: ROUGE-L above this = near-duplicate. Self-Instruct (Wang et al.
                             # 2023 [18]) keeps a new instruction only if ROUGE-L < 0.7 with every existing one.
CANDIDATE_MODE = 'reuse'     # 'reuse': keep the unasked candidates of earlier calls and call the model again only when
                             #   none of them passes the filter, or the last outcome surprised the prediction;
                             # 'every': a new candidates call every round (run r1);
                             # 'once': one candidates call per case, never again (ablation).
REPLAN_SURPRISE = 0.5        # 'reuse' mode: a new candidates call when |found - p_found| > this for the last question
                             # (found = 1 or 0). Our design choice.
V5_QUESTION_JACCARD = 0.65   # v5 only: conservative cross-target lexical duplicate heuristic, not semantic equivalence
V9_MAX_SUSPECT_CHECKS = 3    # v9 only: at most this many doubtful claims are asked first; 2 for the need check + 3 leaves
                             # one of the 6 questions for the normal selection. Our design choice, not tuned.
V5_MIN_SHARED_WORDS = 3     # minimum content-token overlap before the v5 Jaccard check can reject a question

# --- asking the RAG -------------------------------------------------------------------------------------------
RETRIEVE_K = 8               # a fresh search retrieves the top 8, as the original run (pair probe v5)
MAX_NEW_PASSAGES = 3         # a search keeps at most this many passages that were not in the original top 8 (pair probe v5)
MTRAG_RETRIEVE_K = 20        # mtRAG runs retrieved 20 (retrieved_documents), the generator got 5 (profiles.MTRAG, 2026-12-09)

# --- multi-turn (mtRAG) ---------------------------------------------------------------------------------------
HISTORY_ANSWER_CHARS = 1200  # an earlier answer shown to the QG model is cut to this many characters (+ " [...]"): the
                             # earlier answers are long (Raptor ~1000 words each) and are context only, never quoted or
                             # checked. Earlier user messages are shown in full. Our design choice (cost).
NEED_HISTORY_MAX_CHARS = 40000  # mtrag_gen_v3: the need check and the need judge see the earlier conversation IN FULL
                                # (what the generator saw) up to this total; longer -> insufficient_context, not cut.
                                # Longest generation_history in RAG_N: 20,486 chars (Raptor), measured 2026-12-11.

# --- verdict check (code, after the judge) --------------------------------------------------------------------
QUOTE_MIN_CHARS = 8          # a quote must have at least this many characters after normalization (pair probe v6)

# --- UoT-style partition scoring prototype (uot_score.py, 2026-12-10; NOT used by method.py yet) ------------------
OBS_ERROR = 0.2              # observation-model assumption: the chance that the observed outcome is not the one the
                             # label state predicts (covers the LLM's prediction, the RAG's behaviour and the judge
                             # together; NOT a measured judge error rate). Design choice; check 0.1 / 0.2 / 0.3.
OBS_ERROR_SENSITIVITY = (0.1, 0.2, 0.3)
