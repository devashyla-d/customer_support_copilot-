MODEL_NAME = "phi3:mini"
##maximum tokens the model may generate per answer; too low a value truncates answers mid-sentence
LLM_NUM_PREDICT = 400
##controls how many document chunks ChromaDB retrieves for a question
RAG_TOP_K = 5
##is the minimum Chroma similarity score for including a retrieved chunk in the RAG prompt.
RAG_MIN_SIMILARITY_SCORE = 0.35
##controls how many previous customer tickets are considered for context
CUSTOMER_TICKET_CONTEXT_LIMIT = 5
# Compatibility indicator: customer authorization is enforced unconditionally.
ENFORCE_CUSTOMER_AUTHORIZATION = True
ENABLE_LLM_PRE_ROUTER = True
ENABLE_HYBRID_RETRIEVAL = True
HYBRID_TOP_N = 5
HYBRID_RRF_K = 60
HYBRID_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cache approval is opt-in: exact questions and (file, indexed-content) SHA-256
# fingerprints must be reviewed as non-customer-specific before being added.
CACHE_APPROVED_QUESTIONS: frozenset[str] = frozenset()
CACHE_APPROVED_DOCUMENTS: dict[str, tuple[str, str]] = {}