import json
import logging
import math
import re
from datetime import date
from pathlib import Path

import chromadb
import pandas as pd

from embeddings.embedding_service import generate_embedding
from ingestion.chunker import CHUNKS_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings.csv"
CHROMA_DB_PATH = PROJECT_ROOT / "data" / "vector_store" / "chroma_db"
DOCUMENT_REGISTRY_PATH = PROJECT_ROOT / "data" / "structured" / "document_registry.csv"
UPLOAD_REGISTRY_PATH = PROJECT_ROOT / "data" / "structured" / "upload_registry.csv"
COLLECTION_NAME = "enterprise_support_docs"
REQUIRED_COLUMNS = {
	"chunk_id",
	"document_name",
	"chunk_number",
	"embedding_vector",
}

_client = None
_client_path = None
logger = logging.getLogger(__name__)


def _historical_query(question: str) -> bool:
	return bool(re.search(
		r"\b(?:old|previous|prior|archived|historical|former|superseded)\s+"
		r"(?:\w+[\s-]+){0,4}(?:policy|policies|version|rules?|terms?|refund\s+window)\b",
		question, re.IGNORECASE,
	))


def _document_lifecycle() -> dict[str, dict[str, str]]:
	documents = pd.read_csv(DOCUMENT_REGISTRY_PATH, dtype=str, keep_default_na=False)
	uploads = pd.read_csv(UPLOAD_REGISTRY_PATH, dtype=str, keep_default_na=False)
	required = {"document_id", "file_name", "status", "version", "effective_date", "supersedes_document_id"}
	if not required.issubset(documents.columns) or not {"document_name", "status"}.issubset(uploads.columns):
		raise ValueError("Document or upload registry is missing lifecycle columns.")
	if (
		documents["file_name"].duplicated().any()
		or documents["document_id"].duplicated().any()
		or uploads["document_name"].duplicated().any()
	):
		raise ValueError("Document or upload registry contains duplicate document names.")

	lifecycle = {}
	for row in uploads.to_dict("records"):
		status = row["status"].strip().upper()
		if status not in {"ACTIVE", "INACTIVE", "ARCHIVED"}:
			raise ValueError(f"Unknown upload status for '{row['document_name']}': {status}")
		if status == "ACTIVE" and re.search(r"(?:^|[_\W])archived(?:[_\W]|$)", row["document_name"], re.IGNORECASE):
			status = "ARCHIVED"
		lifecycle[row["document_name"]] = {"status": status, "version": "", "effective_date": "", "supersedes_document_id": ""}
	for row in documents.to_dict("records"):
		status = row["status"].strip().upper()
		if status not in {"CURRENT", "ACTIVE", "ARCHIVED", "INACTIVE"}:
			raise ValueError(f"Unknown document status for '{row['file_name']}': {status}")
		effective_date = row["effective_date"].strip()
		if effective_date:
			try:
				start_date = date.fromisoformat(effective_date)
			except ValueError as error:
				raise ValueError(f"Invalid effective date for '{row['file_name']}': {effective_date}") from error
			if start_date > date.today():
				status = "INACTIVE"
		if lifecycle.get(row["file_name"], {}).get("status") == "INACTIVE":
			status = "INACTIVE"
		lifecycle[row["file_name"]] = {
			"status": status,
			"version": row["version"].strip(),
			"effective_date": effective_date,
			"supersedes_document_id": row["supersedes_document_id"].strip(),
		}
	by_id = {row["document_id"]: row["file_name"] for row in documents.to_dict("records")}
	for record in list(lifecycle.values()):
		predecessor = record["supersedes_document_id"]
		if record["status"] in {"CURRENT", "ACTIVE"} and predecessor in by_id:
			lifecycle[by_id[predecessor]]["status"] = "ARCHIVED"
	return lifecycle


def initialize_collection():
	global _client, _client_path

	if _client is None or _client_path != CHROMA_DB_PATH:
		CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
		_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
		_client_path = CHROMA_DB_PATH

	return _client.get_or_create_collection(
		name=COLLECTION_NAME,
		metadata={"hnsw:space": "cosine"},
	)


def _read_embedding_records() -> pd.DataFrame:
	if not EMBEDDINGS_PATH.is_file():
		raise FileNotFoundError("No embeddings file found. Generate embeddings first.")

	records = pd.read_csv(EMBEDDINGS_PATH, keep_default_na=False)
	missing_columns = REQUIRED_COLUMNS.difference(records.columns)
	if missing_columns:
		missing = ", ".join(sorted(missing_columns))
		raise ValueError(f"Embeddings file is missing required columns: {missing}.")

	if not CHUNKS_PATH.is_file():
		raise FileNotFoundError("No chunks file found. Generate document chunks first.")
	chunks = pd.read_csv(CHUNKS_PATH, keep_default_na=False)
	if not {"chunk_id", "chunk_text"}.issubset(chunks.columns):
		raise ValueError("Chunks file must include chunk_id and chunk_text columns.")

	chunk_texts = chunks[["chunk_id", "chunk_text"]].drop_duplicates(
		subset="chunk_id", keep="last"
	)
	records = records.merge(chunk_texts, on="chunk_id", how="left")
	records["chunk_text"] = records["chunk_text"].fillna("")
	return records


def index_embeddings() -> int:
	records = _read_embedding_records()
	records = records.drop_duplicates(subset="chunk_id", keep="last")

	ids = []
	documents = []
	embeddings = []
	metadatas = []

	for row in records.itertuples(index=False):
		chunk_id = str(row.chunk_id).strip()
		document_name = str(row.document_name).strip()
		chunk_text = str(getattr(row, "chunk_text", "")).strip()
		vector_text = str(row.embedding_vector).strip()

		if not chunk_id or not document_name or not chunk_text:
			continue
		if not vector_text:
			raise ValueError(f"Embedding vector is missing for chunk '{chunk_id}'.")

		try:
			vector = json.loads(vector_text)
			vector = [float(value) for value in vector]
			chunk_number = int(row.chunk_number)
		except (TypeError, ValueError, json.JSONDecodeError) as error:
			raise ValueError(f"Invalid embedding record for chunk '{chunk_id}'.") from error

		if not vector or not all(math.isfinite(value) for value in vector):
			raise ValueError(f"Invalid embedding vector for chunk '{chunk_id}'.")

		ids.append(chunk_id)
		documents.append(chunk_text)
		embeddings.append(vector)
		metadatas.append(
			{
				"document_name": document_name,
				"chunk_number": chunk_number,
			}
		)

	if not ids:
		raise ValueError("No valid embedding records are available to index.")

	collection = initialize_collection()
	collection.upsert(
		ids=ids,
		documents=documents,
		embeddings=embeddings,
		metadatas=metadatas,
	)

	indexed_ids = set(ids)
	existing_ids = set(collection.get(include=["metadatas"])["ids"])
	stale_ids = existing_ids - indexed_ids
	if stale_ids:
		collection.delete(ids=sorted(stale_ids))

	return len(ids)


def get_collection_inventory(limit: int = 100) -> tuple[int, list[dict]]:
	if limit < 1:
		raise ValueError("limit must be at least 1.")

	collection = initialize_collection()
	total_count = collection.count()
	if total_count == 0:
		return total_count, []

	result = collection.get(
		limit=min(limit, total_count),
		include=["documents", "metadatas", "embeddings"],
	)
	records = []
	for chunk_id, document, metadata, vector in zip(
		result["ids"],
		result["documents"],
		result["metadatas"],
		result["embeddings"],
	):
		if hasattr(vector, "tolist"):
			vector = vector.tolist()
		records.append(
			{
				"chunk_id": chunk_id,
				"document_name": metadata["document_name"],
				"chunk_number": metadata["chunk_number"],
				"chunk_text": document,
				"embedding_dimensions": len(vector),
				"embedding_vector": vector,
			}
		)
	return total_count, records


def _eligible_documents(question: str, product: str | None = None,
						region: str | None = None, policy_id: str | None = None):
	lifecycle = _document_lifecycle()
	status_order = ("ARCHIVED", "CURRENT", "ACTIVE") if _historical_query(question) else ("CURRENT", "ACTIVE")
	eligible = {name: record for name, record in lifecycle.items() if record["status"] in status_order}
	if product or region or policy_id:
		documents = pd.read_csv(DOCUMENT_REGISTRY_PATH, dtype=str, keep_default_na=False)
		by_name = {row["file_name"]: row for row in documents.to_dict("records")}
		def applicable(name):
			record = by_name.get(name)
			if record is None:
				return False
			for field, value, global_value in (
				("product_scope", product, "all"),
				("region_scope", region, "global"),
				("policy_id", policy_id, ""),
			):
				if not value or field not in record:
					continue
				scopes = [part.strip().casefold() for part in record[field].split(";") if part.strip()]
				normalized = value.strip().casefold()
				if global_value and global_value in scopes:
					continue
				if field == "product_scope":
					if any(re.search(r"(?<!\w)" + re.escape(scope) + r"(?!\w)", normalized) for scope in scopes):
						continue
				elif normalized in scopes:
					continue
				return False
			return True
		eligible = {name: record for name, record in eligible.items() if applicable(name)}
	return eligible, status_order


def _vector_matches(collection, question_embedding, eligible, status_order, top_k):
	collection_size = collection.count()
	historical = status_order[0] == "ARCHIVED"
	matches = []
	for status in status_order:
		names = [name for name, record in eligible.items() if record["status"] == status]
		if not names:
			continue
		results = collection.query(
			query_embeddings=[question_embedding],
			n_results=min(top_k, collection_size),
			where={"document_name": {"$in": names}},
			include=["documents", "metadatas", "distances"],
		)
		limit = top_k - 1 if historical and status == "ARCHIVED" and top_k > 1 else top_k
		for chunk_id, document, metadata, distance in zip(
			results["ids"][0], results["documents"][0],
			results["metadatas"][0], results["distances"][0],
		):
			if status == "ARCHIVED" and len(matches) >= limit:
				break
			matches.append({
				"chunk_id": chunk_id,
				"document_name": metadata["document_name"],
				"chunk_number": metadata["chunk_number"],
				"chunk_text": document,
				"similarity_score": 1.0 - float(distance),
				**eligible[metadata["document_name"]],
			})
	return matches[:top_k]


def search_documents(question: str, top_k: int = 5, *, product: str | None = None,
					 region: str | None = None, policy_id: str | None = None) -> list[dict]:
	if not isinstance(question, str) or not question.strip():
		raise ValueError("Enter a question to search.")
	if top_k < 1:
		raise ValueError("top_k must be at least 1.")

	collection = initialize_collection()
	collection_size = collection.count()
	if collection_size == 0:
		return []

	eligible, status_order = _eligible_documents(question, product, region, policy_id)
	if not eligible:
		logger.warning("No documents have an eligible lifecycle status for retrieval.")
		return []

	return _vector_matches(collection, generate_embedding(question.strip()), eligible, status_order, top_k)
