from pathlib import Path
from html import escape
from contextlib import nullcontext
import os
import re

import streamlit as st
import requests
import pandas as pd

from config import MODEL_NAME, RAG_TOP_K
from decision_engine.decision_service import requires_pii_access_review
from embeddings.embedding_service import (
    generate_embeddings_for_document,
    get_embedding_inventory,
)
from llm.ollama_client import generate_response_stream
from ingestion.chunker import chunk_document, get_saved_chunks, read_document_text, save_chunks
from ingestion.document_manager import DOCUMENTS_DIR, get_document_inventory, save_document
from ingestion.pipeline import process_uploaded_documents
from logs.logger import (
    log_customer_rag_interaction,
    log_decision_interaction,
    log_interaction,
)
from logs.token_metrics import consume_request_summary
from rag.rag_service import answer_question
from rag.response_formatting import citation_details, format_source_links, sanitize_answer
from pre_router.safety_guard import SECRET_CODE_PATTERN
from vectordb.chroma_service import (
    get_collection_inventory,
    index_embeddings,
    search_documents,
)


st.set_page_config(
    page_title="Customer Support Copilot",
    layout="wide",
)

st.html("""
<style>
.stApp, [data-testid="stHeader"] {
    background: #f8fafc;
    color: #374151;
}
.block-container {
    padding-top: 4rem;
    padding-bottom: 1.5rem;
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
[data-testid="stTabPanel"] > [data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
.stApp h1, .stApp h2, .stApp h3 {
    color: #1f2937;
}
.stApp h1 {
    font-size: 1.875rem;
    font-weight: 700;
    margin: 0;
    padding-bottom: 0.5rem;
}
.stApp p, .stApp label {
    color: #374151;
}
.st-key-answer_card {
    background: #ffffff;
    border: 1px solid #e4e9f1;
    border-left: 5px solid #2563eb;
    border-radius: 12px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
    padding: 1rem 1.25rem;
}
.st-key-answer_card h3 {
    font-size: 1.05rem;
    font-weight: 600;
    padding: 0;
    margin: 0;
}
.st-key-answer_card [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0;
}
.st-key-answer_card[data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
.st-key-answer_card [data-testid="stMarkdownContainer"] p {
    line-height: 1.5;
}
.st-key-question_entry {
    position: relative;
}
.st-key-rag_question label p {
    font-size: 14px;
    font-weight: 500;
    color: #6b7280;
}
.st-key-question_entry textarea {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding-right: 15rem;
}
.st-key-question_entry .st-key-question_actions {
    position: absolute;
    right: 0.75rem;
    bottom: 1.15rem;
    width: auto;
    z-index: 1;
}
.st-key-ask_rag_question button {
    background: #2563eb !important;
    color: #ffffff !important;
    border: 0;
    border-radius: 10px;
}
.st-key-ask_rag_question button p {
    color: #ffffff !important;
}
.decision-strip {
    display: flex;
    align-items: stretch;
    gap: 1rem;
    border-radius: 10px;
    padding: 0.4rem 1rem;
    overflow-x: auto;
}
.decision-strip > div {
    min-width: max-content;
}
.decision-strip > div + div {
    border-left: 1px solid currentColor;
    padding-left: 1rem;
}
.decision-label {
    display: block;
    font-size: 0.6875rem;
    font-weight: 600;
    margin-bottom: 0.05rem;
}
.decision-value {
    display: block;
    font-weight: 600;
    font-size: 0.875rem;
}
.decision-primary .decision-value {
    font-size: 1.3rem;
    font-weight: 700;
}
.decision-accounts {
    display: block;
    font-size: 0.8rem;
    margin-top: 0.35rem;
}
.st-key-references h3, .st-key-customer_context h3 {
    font-size: 1.1rem;
}
.st-key-references[data-testid="stVerticalBlock"] {
    gap: 0;
}
.st-key-references [class*="st-key-source_link_"] button {
    min-height: 0;
    padding: 1px 0;
}
.st-key-references [class*="st-key-source_link_"] button p {
    color: #2563eb;
    line-height: 1.25;
}
.st-key-references [class*="st-key-source_link_"] button:hover p {
    text-decoration: underline;
}
.reference-item {
    padding: 1px 0;
    color: #2563eb;
    line-height: 1.25;
}
.context-table-wrapper {
    overflow-x: auto;
}
.context-table {
    border-collapse: collapse;
    width: 100%;
    background: #ffffff;
    color: #374151;
    font-size: 0.875rem;
}
.context-table th, .context-table td {
    border: 1px solid #cbd5e1;
    padding: 0.4rem 0.6rem;
    text-align: left;
    white-space: nowrap;
}
.context-table th {
    background: #f1f5f9;
    color: #1f2937;
}
.status-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 0.15rem 0.6rem;
    font-weight: 600;
}
.status-active { background: #dcfce7; color: #166534; }
.status-suspended { background: #fee2e2; color: #b91c1c; }
.status-pending { background: #fef3c7; color: #b45309; }
</style>
""")


def clear_copilot_result() -> None:
    st.session_state["rag_current_result"] = None
    st.session_state["rag_result_customer_id"] = ""
    st.session_state["rag_metrics"] = None
    st.session_state["rag_error"] = None


def reset_copilot() -> None:
    clear_copilot_result()
    st.session_state["rag_is_processing"] = False
    for key in ("rag_question", "rag_customer_id", "rag_account_id"):
        st.session_state[key] = ""


def start_question() -> None:
    if st.session_state.get("rag_is_processing", False):
        return
    clear_copilot_result()
    consume_request_summary()
    if not st.session_state.get("rag_question", "").strip():
        st.session_state["rag_error"] = ("warning", "Enter a question to ask.")
    else:
        st.session_state["rag_is_processing"] = True


def new_question() -> None:
    if not st.session_state.get("rag_is_processing", False):
        reset_copilot()


title_column, role_column = st.columns([5, 1], vertical_alignment="center", wrap=False)
with title_column:
    st.title("Customer Support Copilot")
with role_column:
    role = st.selectbox(
        "Role", ["Support User", "Admin"], key="demo_role", width=190,
        disabled=st.session_state.get("rag_is_processing", False),
    )
if role not in {"Support User", "Admin"}:
    st.error("Invalid demo role.")
    st.stop()
if st.session_state.get("active_demo_role", role) != role:
    reset_copilot()
    st.session_state.pop("chroma_collection_snapshot", None)
    for key in ("developer_direct_question", "semantic_search_question"):
        st.session_state[key] = ""
st.session_state["active_demo_role"] = role

prompt_file = Path(__file__).resolve().parent / "prompts" / "system_prompt.txt"
system_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.is_file() else ""

def tab_enabled(name: str) -> bool:
    value = os.getenv(name, "true").strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be 'true' or 'false', got {value!r}.")
    return value == "true"


show_admin = role == "Admin" and tab_enabled("COPILOT_SHOW_ADMIN")
show_developer = role == "Admin" and tab_enabled("COPILOT_SHOW_DEVELOPER")
tab_names = ["Copilot"]
if show_admin:
    tab_names.append("Knowledge Management")
if show_developer:
    tab_names.append("Developer Tools")
tabs = dict(zip(tab_names, st.tabs(tab_names))) if role == "Admin" else {}
debug_result = None

with tabs["Copilot"] if role == "Admin" else nullcontext():
    st.session_state.setdefault("rag_current_result", None)
    st.session_state.setdefault("rag_is_processing", False)
    st.session_state.setdefault("rag_result_customer_id", "")
    processing = st.session_state["rag_is_processing"]
    customer_column, account_column = st.columns(2)
    with customer_column:
        customer_id = st.text_input(
            "Customer ID (Optional)",
            help="Provide a Customer ID for customer-specific questions.",
            key="rag_customer_id",
        )
    with account_column:
        account_id = st.text_input(
            "Account ID (Optional)",
            help="Customer-specific access requires an explicitly authorized account ID.",
            key="rag_account_id",
        )
    with st.container(key="question_entry"):
        rag_question = st.text_area(
            "How can I assist you today?",
            placeholder="Ask a customer or policy question...",
            height=100,
            key="rag_question",
        )
        with st.container(horizontal=True, gap="xsmall", key="question_actions"):
            st.button("New Question", key="new_rag_question", on_click=new_question, disabled=processing)
            st.button("Ask ➜", key="ask_rag_question", type="primary", on_click=start_question, disabled=processing)

    response_placeholder = st.empty()
    if processing:
        try:
            loading_text = "### Answer\n\nRetrieving evidence and generating an answer..."
            response_placeholder.markdown(loading_text)
            answer_chunks = []

            def display_answer_chunk(chunk: str) -> None:
                answer_chunks.append(chunk)
                response_placeholder.markdown(
                    f"{loading_text}\n\n{sanitize_answer(''.join(answer_chunks))}"
                )

            result = answer_question(
                rag_question,
                customer_id=customer_id.strip() or None,
                account_id=account_id.strip() or None,
                top_k=RAG_TOP_K,
                on_chunk=display_answer_chunk,
                demo_role=role,
            )
            request_metrics = consume_request_summary()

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

            st.session_state["rag_current_result"] = result
            st.session_state["rag_result_customer_id"] = customer_id.strip()
            st.session_state["rag_metrics"] = request_metrics
        except requests.RequestException:
            st.session_state["rag_error"] = ("error", "Unable to reach Ollama")
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.session_state["rag_error"] = ("error", f"Could not answer from retrieved documents: {error}")
        finally:
            st.session_state["rag_is_processing"] = False
        st.rerun()

    if st.session_state.get("rag_error"):
        severity, message = st.session_state["rag_error"]
        if severity == "warning":
            st.warning(message)
        else:
            st.error(message)

    if not st.session_state["rag_is_processing"] and st.session_state["rag_current_result"] is not None:
        result = st.session_state["rag_current_result"]
        response_placeholder.empty()
        with response_placeholder.container():
            with st.container(key="answer_card"):
                st.subheader("Answer")
                st.markdown(result.answer)

            decision_styles = {
                "RESPOND": ("RESPOND", "#eff6ff", "#1d4ed8"),
                "CLARIFY": ("CLARIFY", "#fefce8", "#ca8a04"),
                "HUMAN_REVIEW": ("HUMAN_APPROVAL", "#fff7ed", "#c2410c"),
                "ESCALATE": ("ESCALATE", "#fef2f2", "#dc2626"),
                "NO_EVIDENCE": ("No Evidence", "#f3f4f6", "#4b5563"),
            }
            decision_label, decision_background, decision_color = decision_styles[result.decision]
            reason_label = (
                "Insufficient Approved Evidence"
                if result.decision == "NO_EVIDENCE"
                else result.reason_code.replace("_", " ").title()
            )
            available_accounts = ""
            if (
                result.decision == "CLARIFY"
                and result.reason_code == "MULTIPLE_ACCOUNTS_FOUND"
                and result.customer_context is not None
                and len(result.customer_context.accounts) > 1
            ):
                account_ids = ", ".join(
                    account.account_id for account in result.customer_context.accounts
                )
                available_accounts = (
                    f'<span class="decision-accounts">Available Accounts: {escape(account_ids)}</span>'
                )
            st.html(
                f'<div class="decision-strip" style="background:{decision_background};color:{decision_color}">'
                f'<div class="decision-primary"><span class="decision-label">Decision</span><span class="decision-value">{escape(decision_label)}</span></div>'
                f'<div><span class="decision-label">Reason</span><span class="decision-value">{escape(reason_label)}</span></div>'
                f'<div><span class="decision-label">Next Step</span><span class="decision-value">{escape(result.next_step)}</span>{available_accounts}</div>'
                "</div>"
            )

            with st.container(key="references"):
                st.subheader("📚 References")
                source_links = format_source_links(result.sources)
                if source_links:
                    for source_index, (source_name, source_file) in enumerate(source_links):
                        extension = Path(source_file).suffix if source_file else ""
                        if extension and source_name.lower().endswith(extension.lower()):
                            source_name = source_name[:-len(extension)]
                        source_path = DOCUMENTS_DIR / source_file if source_file else None
                        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                            if source_path is not None and source_path.is_file():
                                st.download_button(
                                    f"📄 {source_name}",
                                    data=source_path.read_bytes(),
                                    file_name=source_file,
                                    key=f"source_link_{source_index}",
                                    type="tertiary",
                                )
                            else:
                                st.html(f'<div class="reference-item">📄 {escape(source_name)}</div>')
                            if source_file:
                                details = citation_details(result.sources, source_file, DOCUMENTS_DIR)
                                st.html(
                                    f'<span title="{escape(details, quote=True)}" '
                                    f'aria-label="{escape(details, quote=True)}">ⓘ</span>'
                                )
                else:
                    st.write(
                        "No supporting approved source was identified."
                        if result.decision == "NO_EVIDENCE"
                        else "No supporting sources were found."
                    )

            with st.container(key="customer_context"):
                st.subheader("👤 Customer Snapshot")
            context = result.customer_context
            if result.reason_code == "CUSTOMER_ACCESS_AUTHORIZATION_REQUIRED":
                st.write("No Customer Snapshot Available")
                st.info("Customer access authorization is required.")
            elif not st.session_state["rag_result_customer_id"]:
                st.write("No Customer Information Provided")
            elif context is None:
                st.write("No Customer Snapshot Available")
                if result.reason_code == "MULTIPLE_ACCOUNT_IDS":
                    st.info("Provide a single account identifier to view account context.")
                elif result.decision == "ESCALATE":
                    st.info("Account context was not selected for this escalation.")
                else:
                    st.info("No customer was found for this ID.")
            else:
                accounts = context.accounts or [None]
                account_rows = [
                    {
                        "Customer": context.customer_name or "Masked",
                        "Segment": context.customer_segment or "Not available",
                        "Account": account.account_id if account else "Not available",
                        "Status": (account.account_status or "Not available") if account else "Not available",
                        "Product": (account.product_name or "Not available") if account else "Not available",
                        "Plan Tier": (account.plan_tier or "Not available") if account else "Not available",
                        "Refund Policy": (account.refund_policy_type or "Not available") if account else "Not available",
                        "SLA": (account.support_sla or "Not available") if account else "Not available",
                    }
                    for account in accounts
                ]
                columns = list(account_rows[0])
                headings = "".join(f"<th scope=\"col\">{escape(column)}</th>" for column in columns)
                rows = []
                for row in account_rows:
                    cells = []
                    for column in columns:
                        value = str(row[column]).strip()
                        if column == "Status":
                            status = value.casefold()
                            if status in {"active", "suspended", "pending"}:
                                cells.append(
                                    f'<td><span class="status-badge status-{status}">{escape(value)}</span></td>'
                                )
                                continue
                        elif column == "Refund Policy" and value.casefold() == "contract-specific":
                            value = "Contract-Specific"
                        elif column == "SLA":
                            value = re.sub(r"\s*/\s*", " / ", value)
                        cells.append(f"<td>{escape(value)}</td>")
                    rows.append(f"<tr>{''.join(cells)}</tr>")
                st.html(
                    '<div class="context-table-wrapper"><table class="context-table">'
                    f'<thead><tr>{headings}</tr></thead><tbody>{"".join(rows)}</tbody>'
                    "</table></div>"
                )
                structured_sources = [
                    source for source in result.sources
                    if source.get("source_type") == "customer_context"
                ]
                evidence_fields = list(dict.fromkeys(
                    field for source in structured_sources
                    for field in source.get("evidence_fields", [])
                ))
                context_fields = list(dict.fromkeys(
                    field for source in structured_sources
                    for field in source.get("model_context_fields", [])
                ))
                if evidence_fields:
                    st.caption(f"Decision evidence: {', '.join(evidence_fields)}.")
                if context_fields:
                    st.caption(f"Fields supplied to the model: {', '.join(context_fields)}.")
            if role == "Admin":
                with st.expander("TokenOps Metrics"):
                    metrics = st.session_state.get("rag_metrics")
                    if metrics is None:
                        st.caption("Metrics are unavailable for this request.")
                    else:
                        def metric_value(key: str) -> str:
                            value = metrics.get(key)
                            return str(value) if value is not None else "Unavailable"

                        def latency_seconds(key: str) -> str:
                            value = metrics.get(key)
                            return f"{value / 1000:.2f}" if value is not None else "Unavailable"

                        st.caption(f"Retrieval: {'Yes' if metrics['retrieval_executed'] else 'No'}")
                        st.table(
                            pd.DataFrame([
                                {
                                    "Stage": "Pre-router",
                                    "Prompt tokens": metric_value("pre_router_prompt_tokens"),
                                    "Completion tokens": metric_value("pre_router_completion_tokens"),
                                    "Total tokens": metric_value("pre_router_total_tokens"),
                                    "Latency (s)": latency_seconds("pre_router_latency_ms"),
                                },
                                {
                                    "Stage": "Retrieval",
                                    "Prompt tokens": "—",
                                    "Completion tokens": "—",
                                    "Total tokens": "—",
                                    "Latency (s)": latency_seconds("retrieval_latency_ms"),
                                },
                                {
                                    "Stage": "Generation",
                                    "Prompt tokens": metric_value("generation_prompt_tokens"),
                                    "Completion tokens": metric_value("generation_completion_tokens"),
                                    "Total tokens": metric_value("generation_total_tokens"),
                                    "Latency (s)": latency_seconds("generation_latency_ms"),
                                },
                                {
                                    "Stage": "Request total",
                                    "Prompt tokens": "—",
                                    "Completion tokens": "—",
                                    "Total tokens": metric_value("total_llm_tokens"),
                                    "Latency (s)": latency_seconds("total_request_latency_ms"),
                                },
                            ]),
                            hide_index=True,
                            alt="Token usage and latency by request stage",
                        )
        debug_result = result

if show_admin:
    with tabs["Knowledge Management"]:
        with st.expander("Document Management"):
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

if show_developer:
    with tabs["Developer Tools"]:
        if not show_admin:
            document_inventory = get_document_inventory()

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
                elif (
                    requires_pii_access_review(direct_question)
                    or SECRET_CODE_PATTERN.search(direct_question)
                    or re.search(r"\b[AC]\d{4,}\b", direct_question, re.IGNORECASE)
                ):
                    st.warning("Direct model testing does not accept customer identifiers, PII requests, or recovery codes.")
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

        with st.expander("Diagnostics / Semantic Search"):
            st.header("Semantic Search")
            st.caption("Search documents indexed automatically after upload.")
            if debug_result is not None and debug_result.customer_context is not None:
                st.caption(
                    f"Recent ticket records included in context: {len(debug_result.customer_context.tickets)}"
                )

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

        with st.expander("ChromaDB Viewer"):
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

        if debug_result is not None:
            with st.expander("Debug: Final prompt sent to Phi3"):
                if debug_result.debug_prompt is None:
                    st.info(f"Phi3 was not called for the {debug_result.decision} decision.")
                else:
                    st.code(debug_result.debug_prompt, language=None)
