from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from datetime import date
from threading import Lock

from chromadb.errors import ChromaError

import config
from decision_engine.decision_service import EMAIL_ADDRESS_PATTERN
from embeddings.embedding_service import EMBEDDING_MODEL_NAME
from ingestion import document_manager
from logs.token_metrics import record_cache_status, track_retrieval
from pre_router.safety_guard import SECRET_CODE_PATTERN, contains_retrieved_instruction_override
from vectordb import chroma_service as chroma


logger = logging.getLogger(__name__)
_MAX_ENTRIES = 32
_cache: OrderedDict[tuple[str, int], tuple[str, list[dict]]] = OrderedDict()
_lock = Lock()
_last_signature: str | None = None
_IDENTIFIER = re.compile(r"\b(?:C|A)\d{4,}\b", re.IGNORECASE)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _clear_cache() -> None:
    global _last_signature
    with _lock:
        _cache.clear()
        _last_signature = None


def _snapshot() -> tuple[str, dict[str, tuple[str, str]], dict[str, dict[str, str]]]:
    lifecycle = chroma._document_lifecycle()
    collection = chroma.initialize_collection()
    records = collection.get(include=["documents", "metadatas", "embeddings"])
    per_document: dict[str, list] = {}
    for chunk_id, text, metadata, vector in zip(
        records["ids"], records["documents"], records["metadatas"], records["embeddings"], strict=True
    ):
        if not isinstance(metadata, dict) or not isinstance(text, str) or not metadata.get("document_name"):
            raise ValueError("Indexed knowledge has missing content or document metadata.")
        name = metadata["document_name"]
        values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        per_document.setdefault(name, []).append([chunk_id, text, metadata, values])

    files = {}
    for path in sorted(document_manager.DOCUMENTS_DIR.iterdir()):
        if path.is_file():
            files[path.name] = _digest(path.read_bytes())
    fingerprints = {
        name: (files[name], _digest(json.dumps(sorted(rows, key=lambda row: row[0]),
                                                sort_keys=True, ensure_ascii=True).encode()))
        for name, rows in per_document.items() if name in files
    }
    index_files = []
    if not chroma.CHROMA_DB_PATH.is_dir():
        raise FileNotFoundError("Chroma index directory is unavailable.")
    for path in sorted(chroma.CHROMA_DB_PATH.rglob("*")):
        if path.is_file():
            stat = path.stat()
            index_files.append((str(path.relative_to(chroma.CHROMA_DB_PATH)), stat.st_size, stat.st_mtime_ns))
    state = {
        "date": date.today().isoformat(),
        "model": EMBEDDING_MODEL_NAME,
        "retrieval_config": {
            "hybrid": config.ENABLE_HYBRID_RETRIEVAL,
            "top_k": config.RAG_TOP_K,
            "top_n": config.HYBRID_TOP_N,
            "rrf_k": config.HYBRID_RRF_K,
            "reranker": config.HYBRID_RERANKER_MODEL,
            "minimum_similarity": config.RAG_MIN_SIMILARITY_SCORE,
        },
        "registries": [_digest(chroma.DOCUMENT_REGISTRY_PATH.read_bytes()),
                       _digest(chroma.UPLOAD_REGISTRY_PATH.read_bytes())],
        "processed": [_digest(chroma.CHUNKS_PATH.read_bytes()), _digest(chroma.EMBEDDINGS_PATH.read_bytes())],
        "documents": files,
        "index_files": index_files,
        "indexed_documents": {
            name: _digest(json.dumps(sorted(rows, key=lambda row: row[0]),
                                     sort_keys=True, ensure_ascii=True).encode())
            for name, rows in per_document.items()
        },
        "approvals": {
            "questions": sorted(_digest(question.encode()) for question in config.CACHE_APPROVED_QUESTIONS),
            "documents": config.CACHE_APPROVED_DOCUMENTS,
        },
    }
    signature = _digest(json.dumps(state, sort_keys=True).encode())
    return signature, fingerprints, lifecycle


def _approved(sources: list[dict], question: str, fingerprints: dict, lifecycle: dict) -> bool:
    allowed_statuses = {"ARCHIVED", "CURRENT", "ACTIVE"} if chroma._historical_query(question) else {"CURRENT", "ACTIVE"}
    if not sources:
        return False
    for source in sources:
        name = source.get("document_name")
        text = source.get("chunk_text")
        current = lifecycle.get(name)
        if (
            not isinstance(name, str)
            or not isinstance(text, str)
            or source.get("source_type", "knowledge_document") != "knowledge_document"
            or name not in fingerprints
            or config.CACHE_APPROVED_DOCUMENTS.get(name) != fingerprints[name]
            or current is None
            or current["status"] not in allowed_statuses
            or any(source.get(field) != current[field] for field in current)
            or EMAIL_ADDRESS_PATTERN.search(text)
            or _IDENTIFIER.search(text)
            or SECRET_CODE_PATTERN.search(text)
            or contains_retrieved_instruction_override(text)
        ):
            return False
    return True


def search_approved_knowledge(
    question: str,
    top_k: int,
    search: Callable[..., list[dict]],
    *,
    eligible: bool,
) -> list[dict]:
    global _last_signature
    if not config.CACHE_APPROVED_QUESTIONS or not config.CACHE_APPROVED_DOCUMENTS:
        _clear_cache()
        return search(question, top_k=top_k)
    if (
        not eligible or question not in config.CACHE_APPROVED_QUESTIONS
        or EMAIL_ADDRESS_PATTERN.search(question) or _IDENTIFIER.search(question)
        or SECRET_CODE_PATTERN.search(question)
    ):
        return search(question, top_k=top_k)

    try:
        with track_retrieval(executed=False):
            signature, fingerprints, lifecycle = _snapshot()
            key = (_digest(question.encode()), top_k)
            with _lock:
                if _last_signature != signature:
                    _cache.clear()
                    _last_signature = signature
                cached = _cache.get(key)
                if cached and cached[0] == signature and _approved(cached[1], question, fingerprints, lifecycle):
                    _cache.move_to_end(key)
                    record_cache_status("HIT")
                    return deepcopy(cached[1])
                _cache.pop(key, None)
    except (ChromaError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        logger.warning("Knowledge cache validation failed; bypassing cache (%s).", type(error).__name__)
        _clear_cache()
        return search(question, top_k=top_k)

    results = search(question, top_k=top_k)
    try:
        with track_retrieval(executed=False):
            final_signature, fingerprints, lifecycle = _snapshot()
            if signature == final_signature and _approved(results, question, fingerprints, lifecycle):
                with _lock:
                    if _last_signature != signature:
                        _cache.clear()
                        _last_signature = signature
                    _cache[key] = (signature, deepcopy(results))
                    _cache.move_to_end(key)
                    while len(_cache) > _MAX_ENTRIES:
                        _cache.popitem(last=False)
                record_cache_status("MISS")
    except (ChromaError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        logger.warning("Knowledge cache validation failed; result was not cached (%s).", type(error).__name__)
        _clear_cache()
    return results
