from collections.abc import Callable, Iterable
from pathlib import Path

from embeddings.embedding_service import generate_embeddings_for_document
from ingestion.chunker import chunk_document, read_document_text, save_chunks
from ingestion.document_manager import save_document
from vectordb.chroma_service import index_embeddings


ProgressCallback = Callable[[str], None] | None


def process_uploaded_documents(
    uploaded_files: Iterable,
    progress_callback: ProgressCallback = None,
) -> dict:
    summary = {
        "documents_processed": 0,
        "chunks_generated": 0,
        "embeddings_generated": 0,
        "indexed_records": 0,
        "errors": [],
    }
    embeddings_ready = False

    def report(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    for uploaded_file in uploaded_files:
        document_name = Path(uploaded_file.name).name
        report(f"Processing {document_name}...")

        try:
            saved_document = save_document(uploaded_file)
            document_name = saved_document["document_name"]
            report(f"Upload complete: {document_name}")
        except Exception as error:
            summary["errors"].append(f"{document_name}: upload failed: {error}")
            report(f"Upload failed: {document_name}")
            continue

        try:
            document_text = read_document_text(document_name)
            chunks = chunk_document(document_name, document_text)
            save_chunks(chunks)
            summary["chunks_generated"] += len(chunks)
            report(f"Chunks generated: {document_name} ({len(chunks)})")
        except Exception as error:
            summary["errors"].append(f"{document_name}: chunking failed: {error}")
            report(f"Chunking failed: {document_name}")
            continue

        try:
            embeddings = generate_embeddings_for_document(document_name)
            summary["embeddings_generated"] += len(embeddings)
            summary["documents_processed"] += 1
            embeddings_ready = True
            report(f"Embeddings generated: {document_name} ({len(embeddings)})")
        except Exception as error:
            summary["errors"].append(f"{document_name}: embedding failed: {error}")
            report(f"Embedding generation failed: {document_name}")

    if embeddings_ready:
        try:
            summary["indexed_records"] = index_embeddings()
            report(f"ChromaDB updated: {summary['indexed_records']} records indexed")
        except Exception as error:
            summary["errors"].append(f"ChromaDB indexing failed: {error}")
            report("ChromaDB indexing failed")
    else:
        report("No new embeddings were available to index")

    return summary