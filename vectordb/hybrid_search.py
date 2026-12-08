from __future__ import annotations

import math
import re
from collections import Counter
from threading import Lock

import config
from embeddings.embedding_service import generate_embedding
from vectordb import chroma_service as chroma


_STOPWORDS = frozenset(
    "a an and are as at be can did do does for how i in is it of on or the this to was what which".split()
)
_reranker = None
_reranker_name = None
_lock = Lock()


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return {word[:-1] if len(word) > 4 and word.endswith("s") else word
            for word in words if word not in _STOPWORDS}


def _cosine(left, right) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(left, right, strict=True))
    denominator = math.sqrt(sum(float(x) ** 2 for x in left) * sum(float(x) ** 2 for x in right))
    if not denominator:
        raise ValueError("Cannot compare an empty or zero-length embedding.")
    return dot / denominator


def retrieve_candidates(question: str, top_k: int = 5, *, product: str | None = None,
                        region: str | None = None, policy_id: str | None = None) -> list[dict]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question to search.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if config.HYBRID_RRF_K < 1:
        raise ValueError("HYBRID_RRF_K must be at least 1.")
    collection = chroma.initialize_collection()
    if not collection.count():
        return []
    eligible, status_order = chroma._eligible_documents(question, product, region, policy_id)
    if not eligible:
        return []
    embedding = generate_embedding(question.strip())
    vectors = chroma._vector_matches(collection, embedding, eligible, status_order, top_k)
    records = collection.get(
        where={"document_name": {"$in": list(eligible)}},
        include=["documents", "metadatas", "embeddings"],
    )
    query_tokens = _tokens(question)
    rows = []
    document_frequency: Counter[str] = Counter()
    for chunk_id, text, metadata, vector in zip(
        records["ids"], records["documents"], records["metadatas"], records["embeddings"], strict=True
    ):
        words = _tokens(text)
        document_frequency.update(words & query_tokens)
        rows.append((chunk_id, text, metadata, vector, words))
    keywords = []
    minimum_matches = min(2, len(query_tokens))
    for chunk_id, text, metadata, vector, words in rows:
        overlap = words & query_tokens
        if not minimum_matches or len(overlap) < minimum_matches:
            continue
        name = metadata["document_name"]
        score = sum(math.log((len(rows) + 1) / (document_frequency[word] + 1)) + 1 for word in overlap)
        keywords.append((score, {
            "chunk_id": chunk_id, "document_name": name,
            "chunk_number": metadata["chunk_number"], "chunk_text": text,
            "similarity_score": _cosine(embedding, vector), **eligible[name],
        }))
    order = {status: position for position, status in enumerate(status_order)}
    keywords.sort(key=lambda item: (order[item[1]["status"]], -item[0], item[1]["chunk_id"]))
    keyword_results = limit_candidates(question, [source for _, source in keywords], top_k)
    fused: dict[str, dict] = {}
    for list_name, results in (("vector", vectors), ("keyword", keyword_results)):
        for rank, source in enumerate(results, start=1):
            entry = fused.setdefault(source["chunk_id"], {**source, "fusion_score": 0.0})
            entry["fusion_score"] += 1 / (config.HYBRID_RRF_K + rank)
            entry[f"{list_name}_rank"] = rank
    relevant = [source for source in fused.values()
                if "keyword_rank" in source or source["similarity_score"] >= config.RAG_MIN_SIMILARITY_SCORE]
    return sorted(relevant, key=lambda source: (
        order[source["status"]], -source["fusion_score"], source["chunk_id"]
    ))


def _get_reranker():
    global _reranker, _reranker_name
    with _lock:
        if _reranker is None or _reranker_name != config.HYBRID_RERANKER_MODEL:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(config.HYBRID_RERANKER_MODEL, local_files_only=True)
            _reranker_name = config.HYBRID_RERANKER_MODEL
    return _reranker


def limit_candidates(question: str, ranked: list[dict], top_n: int) -> list[dict]:
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if chroma._historical_query(question) and top_n > 1:
        archived = [source for source in ranked if source["status"] == "ARCHIVED"]
        current = [source for source in ranked if source["status"] != "ARCHIVED"]
        if archived and current:
            selected = archived[:top_n - 1]
            return (selected + current)[:top_n]
    return ranked[:top_n]


def rerank_candidates(question: str, candidates: list[dict], top_n: int) -> list[dict]:
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if not candidates:
        return []
    scores = _get_reranker().predict(
        [(question, source["chunk_text"]) for source in candidates], show_progress_bar=False
    )
    ranked = [{**source, "rerank_score": float(score)}
              for source, score in zip(candidates, scores, strict=True)]
    order = {"ARCHIVED": 0, "CURRENT": 1, "ACTIVE": 2} if chroma._historical_query(question) else {
        "CURRENT": 0, "ACTIVE": 1,
    }
    ranked.sort(key=lambda source: (order[source["status"]], -source["rerank_score"], source["chunk_id"]))
    return limit_candidates(question, ranked, top_n)


def search_documents(question: str, top_k: int = 5, *, product: str | None = None,
                     region: str | None = None, policy_id: str | None = None) -> list[dict]:
    candidates = retrieve_candidates(question, top_k, product=product, region=region, policy_id=policy_id)
    return rerank_candidates(question, candidates, min(top_k, config.HYBRID_TOP_N))
