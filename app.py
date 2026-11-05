from pathlib import Path
import re

import streamlit as st
import requests
import pandas as pd

from config import MODEL_NAME, RAG_TOP_K
from embeddings.embedding_service import (
    generate_embeddings_for_document,
    get_embedding_inventory,
)
from llm.ollama_client import generate_response_stream
from ingestion.chunker import chunk_document, get_saved_chunks, read_document_text, save_chunks
from ingestion.document_manager import get_document_inventory, save_document
from ingestion.pipeline import process_uploaded_documents
from logs.logger import (
    log_customer_rag_interaction,
    log_decision_interaction,
    log_interaction,
)
from rag.rag_service import answer_question
from vectordb.chroma_service import (
    get_collection_inventory,
    index_embeddings,
    search_documents,
)


def _display_source_name(document_name: str) -> str:
    display_name = Path(document_name).name
    while Path(display_name).suffix.lower() in {".pdf", ".txt", ".md"}:
        display_name = Path(display_name).stem
    return re.sub(r"^\d+_", "", display_name)


st.set_page_config(
    page_title="Customer Support Copilot",
    layout="wide",
)

st.title("Customer Support Copilot")
prompt_file = Path(__file__).resolve().parent / "prompts" / "system_prompt.txt"
system_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.is_file() else ""

st.header("Customer Support Copilot")
st.caption("Answers use this customer's account context and relevant support documents.")
customer_id = st.text_input(
    "Customer ID (Optional)",
    help="Provide a Customer ID for customer-specific questions.",
    key="rag_customer_id",
)
rag_question = st.text_area(
    "Enter your question",
    height=120,
    key="rag_question",
)

if st.button("Ask", key="ask_rag_question"):
    if not rag_question.strip():
        st.warning("Enter a question to ask.")
    else:
        try:
            st.subheader("Answer")
            answer_placeholder = st.empty()
            answer_chunks = []

            def display_answer_chunk(chunk: str) -> None:
                answer_chunks.append(chunk)
                answer_placeholder.markdown("".join(answer_chunks))

            with st.spinner("Retrieving evidence and generating an answer..."):
                result = answer_question(
                    rag_question,
                    customer_id=customer_id.strip() or None,
                    top_k=RAG_TOP_K,
                    on_chunk=display_answer_chunk,
                )

            log_customer_rag_interaction(
                customer_id.strip(),
                result.customer_context is not None,
                rag_question.strip(),
                result.knowledge_sources,
                result.answer,
            )
            log_decision_interaction(
                result.decision,
                result.reason_code,
                rag_question.strip(),
                customer_id.strip() or None,
                result.sources,
                result.answer,
                result.next_step,
            )

            st.subheader("Decision")
            st.write(result.decision)
            st.subheader("Reason Code")
            st.write(result.reason_code)
            st.subheader("Answer")
            answer_placeholder.markdown(result.answer)
            st.subheader("Next Step")
            st.write(result.next_step)

            st.subheader("Customer Context")
            context = result.customer_context
            if not customer_id.strip():
                st.info("Not Provided")
            elif context is None:
                st.info("No customer was found for this ID.")
            else:
                account_rows = [
                    {
                        "Customer Name": context.customer_name,
                        "Customer Segment": context.customer_segment,
                        "Account ID": account.account_id,
                        "Account Status": account.account_status,
                        "Product": account.product_name,
                        "Plan Tier": account.plan_tier,
                        "Refund Policy Type": account.refund_policy_type,
                        "Support SLA": account.support_sla,
                    }
                    for account in context.accounts
                ]
                if account_rows:
                    st.dataframe(
                        pd.DataFrame(account_rows),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.write(
                        {
                            "Customer Name": context.customer_name,
                            "Customer Segment": context.customer_segment,
                            "Account Status": None,
                            "Product": None,
                            "Plan Tier": None,
                            "Refund Policy Type": None,
                            "Support SLA": None,
                        }
                    )
                st.caption(
                    f"Recent ticket records included in context: {len(context.tickets)}"
                )

            st.subheader("Sources")
            if result.sources:
                source_rows = [
                    (
                        {
                            "Source Type": "Customer Context",
                            "Source": source["document_name"],
                            "Reference": source["reference"],
                        }
                        if source.get("source_type") == "customer_context"
                        else {
                            "Source Type": "Knowledge Document",
                            "Source": _display_source_name(source["document_name"]),
                            "Reference": f"Chunk {source['chunk_number']}",
                        }
                    )
                    for source in result.sources
                ]
                st.dataframe(pd.DataFrame(source_rows), width="stretch", hide_index=True)
            else:
                st.write("No supporting sources were found.")

            with st.expander("Debug: Final prompt sent to Phi3"):
                if result.debug_prompt is None:
                    st.info(f"Phi3 was not called for the {result.decision} decision.")
                else:
                    st.code(result.debug_prompt, language=None)
        except requests.RequestException:
            answer_placeholder.empty()
            st.error("Unable to reach Ollama")
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not answer from retrieved documents: {error}")

with st.expander("Developer/Test: Direct Phi3 Chat"):
    st.caption("This optional path bypasses retrieval and sends the question directly to Phi3.")
    direct_question = st.text_area(
        "Enter a direct model test question",
        height=100,
        key="developer_direct_question",
    )

    if st.button("Send directly to Phi3", key="direct_phi3_submit"):
        if not direct_question.strip():
            st.warning("Enter a question to ask Phi3.")
        else:
            direct_prompt = (
                f"{system_prompt.strip()}\n\nCustomer Question:\n\n"
                f"{direct_question.strip()}"
            ).strip()
            direct_response_placeholder = st.empty()
            direct_response_chunks = []

            try:
                with st.spinner("Generating direct Phi3 response..."):
                    for chunk in generate_response_stream(
                        direct_prompt,
                        model=MODEL_NAME,
                    ):
                        direct_response_chunks.append(chunk)
                        direct_response_placeholder.markdown(
                            "".join(direct_response_chunks)
                        )

                direct_response = "".join(direct_response_chunks)
                log_interaction(direct_question.strip(), direct_response, MODEL_NAME)
                direct_response_placeholder.markdown(direct_response)
            except requests.RequestException:
                direct_response_placeholder.empty()
                st.error("Unable to reach Ollama")

st.divider()
st.header("Document Upload")
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT, or Markdown files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
    key="support_documents",
)

if st.button(
    "Upload and Process Documents",
    disabled=not uploaded_files,
    key="upload_process_documents",
):
    with st.status("Processing uploaded documents...", expanded=True) as processing:
        summary = process_uploaded_documents(
            uploaded_files,
            progress_callback=processing.write,
        )
        processing.update(
            label=(
                "Processing finished with errors"
                if summary["errors"]
                else "Documents are ready for search"
            ),
            state="error" if summary["errors"] else "complete",
        )

    st.subheader("Processing Summary")
    summary_columns = st.columns(4)
    summary_columns[0].metric("Documents Processed", summary["documents_processed"])
    summary_columns[1].metric("Chunks Generated", summary["chunks_generated"])
    summary_columns[2].metric("Embeddings Generated", summary["embeddings_generated"])
    summary_columns[3].metric("Indexed Records", summary["indexed_records"])
    for error in summary["errors"]:
        st.error(error)

st.subheader("Document Inventory")
document_inventory = get_document_inventory()
st.dataframe(document_inventory, width="stretch", hide_index=True)

with st.expander("Developer Tools / Advanced Actions"):
    st.caption("Manual processing tools for troubleshooting or reprocessing documents.")

    st.header("Generate Chunks")
    document_names = document_inventory["document_name"].dropna().astype(str).unique().tolist()

    if not document_names:
        st.info("Upload a document before generating chunks.")
    else:
        selected_document = st.selectbox("Select uploaded document", document_names)

        if st.button("Generate Chunks", key="generate_chunks"):
            try:
                document_text = read_document_text(selected_document)
                generated_chunks = chunk_document(selected_document, document_text)
                save_chunks(generated_chunks)
                st.success(f"Generated and saved {len(generated_chunks)} chunks.")
            except (FileNotFoundError, OSError, ValueError) as error:
                st.error(f"Could not generate chunks: {error}")

        saved_chunks = get_saved_chunks(selected_document)
        if saved_chunks.empty:
            st.info("No chunks have been generated for this document yet.")
        else:
            display_chunks = saved_chunks[
                ["document_name", "chunk_number", "chunk_text"]
            ].rename(
                columns={
                    "document_name": "Document Name",
                    "chunk_number": "Chunk Number",
                    "chunk_text": "Chunk Text",
                }
            )
            st.dataframe(display_chunks, width="stretch", hide_index=True)

    st.divider()
    st.header("Embeddings")
    chunk_inventory = get_saved_chunks()
    chunk_document_names = (
        chunk_inventory["document_name"].dropna().astype(str).unique().tolist()
    )

    if not chunk_document_names:
        st.info("Generate document chunks before creating embeddings.")
    else:
        selected_embedding_document = st.selectbox(
            "Select document for embeddings",
            chunk_document_names,
            key="embedding_document",
        )

        if st.button("Generate embeddings", key="generate_embeddings"):
            try:
                with st.spinner("Generating embeddings..."):
                    generated_embeddings = generate_embeddings_for_document(
                        selected_embedding_document
                    )
                st.success(f"Generated {len(generated_embeddings)} embeddings.")
            except (FileNotFoundError, OSError, ValueError) as error:
                st.error(f"Could not generate embeddings: {error}")

        embedding_inventory = get_embedding_inventory(selected_embedding_document)
        if embedding_inventory.empty:
            st.info("No embeddings have been generated for this document yet.")
        else:
            st.dataframe(embedding_inventory, width="stretch", hide_index=True)

    st.divider()
    st.header("ChromaDB Indexing")
    if st.button("Index / Reindex Embeddings", key="index_chroma_embeddings"):
        try:
            with st.spinner("Indexing embeddings in ChromaDB..."):
                indexed_count = index_embeddings()
            st.success(f"Indexed {indexed_count} chunks in ChromaDB.")
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not index embeddings: {error}")

st.divider()
st.header("Semantic Search")
st.caption("Search documents indexed automatically after upload.")

semantic_question = st.text_input(
    "Enter a question to search indexed documents",
    key="semantic_search_question",
)

if st.button("Search", key="semantic_search"):
    if not semantic_question.strip():
        st.warning("Enter a question to search.")
    else:
        try:
            with st.spinner("Searching indexed chunks..."):
                search_results = search_documents(semantic_question, top_k=5)

            if search_results:
                display_results = pd.DataFrame(search_results)[
                    ["document_name", "chunk_number", "chunk_text", "similarity_score"]
                ].rename(
                    columns={
                        "document_name": "Document Name",
                        "chunk_number": "Chunk Number",
                        "chunk_text": "Chunk Text",
                        "similarity_score": "Similarity Score",
                    }
                )
                st.dataframe(display_results, width="stretch", hide_index=True)
            else:
                st.info("No indexed chunks found. Index embeddings before searching.")
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not search documents: {error}")

st.divider()
st.header("ChromaDB Collection")
st.caption("Read-only view of the persistent enterprise_support_docs collection.")
collection_limit = st.number_input(
    "Maximum records to display",
    min_value=1,
    max_value=1000,
    value=100,
    step=50,
    key="chroma_collection_limit",
)

if st.button("Refresh collection view", key="refresh_chroma_collection"):
    try:
        with st.spinner("Loading collection records..."):
            collection_count, collection_records = get_collection_inventory(
                int(collection_limit)
            )
        st.session_state["chroma_collection_snapshot"] = {
                "count": collection_count,
                "records": collection_records,
            }
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load the ChromaDB collection: {error}")

collection_snapshot = st.session_state.get("chroma_collection_snapshot")
if collection_snapshot is None:
    st.info("Refresh the view to inspect the current ChromaDB collection.")
else:
    st.metric("Indexed chunks", collection_snapshot["count"])
    collection_records = collection_snapshot["records"]
    if not collection_records:
        st.info("The collection is empty. Index embeddings before viewing records.")
    else:
        collection_table = pd.DataFrame(collection_records)[
            [
                "chunk_id",
                "document_name",
                "chunk_number",
                "chunk_text",
                "embedding_dimensions",
            ]
        ].rename(
            columns={
                "chunk_id": "Chunk ID",
                "document_name": "Document Name",
                "chunk_number": "Chunk Number",
                "chunk_text": "Chunk Text",
                "embedding_dimensions": "Vector Dimensions",
            }
        )
        st.dataframe(collection_table, width="stretch", hide_index=True)

        selected_chunk_id = st.selectbox(
            "Inspect stored vector",
            [record["chunk_id"] for record in collection_records],
            key="inspect_chroma_vector",
        )
        selected_record = next(
            record
            for record in collection_records
            if record["chunk_id"] == selected_chunk_id
        )
        with st.expander("Show raw embedding vector"):
            st.json(selected_record["embedding_vector"])
