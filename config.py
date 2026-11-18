MODEL_NAME = "phi3:mini"
##maximum tokens the model may generate per answer; too low a value truncates answers mid-sentence
LLM_NUM_PREDICT = 400
##controls how many document chunks ChromaDB retrieves for a question
RAG_TOP_K = 5
##is the minimum Chroma similarity score for including a retrieved chunk in the RAG prompt.
RAG_MIN_SIMILARITY_SCORE = 0.35
##controls how many previous customer tickets are considered for context
CUSTOMER_TICKET_CONTEXT_LIMIT = 5
ENFORCE_CUSTOMER_AUTHORIZATION = False