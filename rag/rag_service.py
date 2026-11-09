from dataclasses import replace
from collections.abc import Callable
from pathlib import Path

from config import MODEL_NAME, RAG_MIN_SIMILARITY_SCORE, RAG_TOP_K
from customer_service import AccountContext, CustomerContext, get_customer_context
from decision_engine.decision_service import (
    DecisionResult,
    NO_EVIDENCE,
    evaluate_request,
    requested_account_ids,
)
from llm.ollama_client import generate_response, generate_response_stream
from rag.response_formatting import (
    display_document_name,
    sanitize_answer,
    scrub_internal_identifiers,
    trim_incomplete_ending,
)
from vectordb.chroma_service import search_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"

RAG_INSTRUCTIONS = """Use both the supplied customer context and the reference material.
For customer-specific questions, prefer facts from that customer's context.
Use only information provided in these sections. Do not use external knowledge.
If the answer cannot be determined from the supplied information, respond with:
NO_EVIDENCE

Response requirements:
- Write a concise but complete customer-facing answer in clear, professional business language.
- Summarize the reference material in your own words instead of quoting it or describing where it came from.
- Include important cautions, limitations, conditions, or next steps found in the material.
- Keep the answer focused on the question: about 3 to 6 sentences, or a short list, ending with a complete sentence.
- Do not stop after summarizing a single sentence. Write full sentences, not fragments, and finish every thought.
- Answer only the question asked. Do not add unrelated topics or write further questions or answers.
- Do not list sources, citations, or document names. Sources are added separately.
- Never mention or use any backend or retrieval detail, including: chunk IDs or chunk numbers, embedding IDs, vector IDs, similarity or retrieval scores, ChromaDB or SQLite, internal document identifiers or codes (for example, codes shaped like ABC-XYZ-123), or phrases such as "retrieved chunk", "vector search", or "the retrieved context".
- Refer to policies by their plain business meaning, for example "the privacy request procedure", never by identifier.
- Never infer or promise a refund, entitlement, commercial exception, or contract interpretation unless the supplied evidence explicitly supports that determination for the selected account. Otherwise explain that review is required.
- Contract-specific refund terms take precedence over standard refund rules; never apply a standard rule to a contract-specific account without explicit supporting contract terms.
- Treat archived reference material as historical and superseded, never as current policy. Do not speculate about current rules when the evidence does not state them.
"""


def _build_context(results: list[dict]) -> str:
    context_blocks = []
    for source_number, result in enumerate(results, start=1):
        context_blocks.append(
            "\n".join(
                [
                    f"Reference Material {source_number}",
                    f"Document Title: {display_document_name(result['document_name'])}",
                    f"Policy status: {result.get('status', 'UNKNOWN')}",
                    f"Content: {scrub_internal_identifiers(result['chunk_text'])}",
                ]
            )
        )
    return "\n\n".join(context_blocks)


def _add_context_fields(lines: list[str], label: str, fields: dict) -> None:
    available_fields = [
        f"{name}: {value}"
        for name, value in fields.items()
        if value is not None and str(value).strip()
    ]
    if available_fields:
        lines.append(f"{label}:")
        lines.extend(available_fields)


def _build_customer_context(context: CustomerContext) -> str:
    lines = []
    _add_context_fields(
        lines,
        "Customer",
        {
            "Customer Name": context.customer_name,
            "Customer Segment": context.customer_segment,
            "Region": context.region,
        },
    )

    for index, account in enumerate(context.accounts, start=1):
        _add_context_fields(
            lines,
            f"Account {index}",
            {
                "Account ID": account.account_id,
                "Account Status": account.account_status,
                "Product": account.product_name,
                "Plan Tier": account.plan_tier,
                "Refund Policy Type": account.refund_policy_type,
                "Support SLA": account.support_sla,
                "Support Region": account.support_region,
                "Licensed Seats": account.licensed_seats,
                "Auto Renew": account.auto_renew_flag,
                "Monthly Price": account.monthly_price,
                "Currency": account.currency_code,
                "Renewal Date": account.renewal_date,
            },
        )

    for index, ticket in enumerate(context.tickets, start=1):
        _add_context_fields(
            lines,
            f"Recent Ticket {index}",
            {
                "Ticket ID": ticket.ticket_id,
                "Account ID": ticket.account_id,
                "Intent": ticket.intent_category,
                "Severity": ticket.severity,
                "Status": ticket.ticket_status,
                "Opened At": ticket.opened_at,
                "Title": ticket.title,
                "Resolution Summary": ticket.resolution_summary,
                "Sentiment": ticket.sentiment,
            },
        )

    if not lines:
        return ""
    return "\n".join([f"Customer ID: {context.customer_id}", *lines])


def _build_prompt(question: str, customer_context: str, knowledge_context: str) -> str:
    system_prompt = (
        SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if SYSTEM_PROMPT_PATH.is_file()
        else "You are a customer support assistant."
    )
    return f"""{system_prompt}

{RAG_INSTRUCTIONS}

Customer Context:
{customer_context or "No structured customer facts are available."}

Reference Material:
{knowledge_context or "No relevant reference material is available."}

User Question:
{question}

Answer:"""


def answer_question(
    question: str,
    customer_id: str | None = None,
    top_k: int = RAG_TOP_K,
    on_chunk: Callable[[str], None] | None = None,
    account_id: str | None = None,
) -> DecisionResult:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question to ask.")
    if customer_id is not None and not isinstance(customer_id, str):
        raise ValueError("customer_id must be a string or None.")
    if account_id is not None and not isinstance(account_id, str):
        raise ValueError("account_id must be a string or None.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    normalized_customer_id = customer_id.strip() if customer_id else None
    normalized_account_id = account_id.strip() if account_id else None
    requested_ids = requested_account_ids(question, normalized_account_id)
    selected_id = next(iter(requested_ids)) if len(requested_ids) == 1 else None
    customer_context = (
        get_customer_context(normalized_customer_id, account_id=selected_id)
        if normalized_customer_id is not None
        else None
    )

    retrieved = search_documents(question.strip(), top_k=top_k)
    knowledge_sources = [
        result
        for result in retrieved
        if result["similarity_score"] >= RAG_MIN_SIMILARITY_SCORE
    ]

    decision = evaluate_request(
        question=question.strip(),
        customer_id=normalized_customer_id or None,
        customer_context=customer_context,
        knowledge_sources=knowledge_sources,
        account_id=normalized_account_id,
    )
    if decision.decision != "RESPOND":
        return decision
    if decision.answer:
        return decision

    customer_context = decision.customer_context
    customer_context_text = (
        _build_customer_context(customer_context)
        if customer_context is not None
        else ""
    )
    knowledge_context = _build_context(knowledge_sources)
    prompt = _build_prompt(
        question.strip(),
        customer_context_text,
        knowledge_context,
    )
    if on_chunk is None:
        answer = generate_response(prompt, model=MODEL_NAME).strip()
    else:
        answer_chunks = []
        for chunk in generate_response_stream(prompt, model=MODEL_NAME):
            answer_chunks.append(chunk)
            on_chunk(chunk)
        answer = "".join(answer_chunks).strip()

    if answer.splitlines() and answer.splitlines()[0].strip() == NO_EVIDENCE:
        return replace(
            decision,
            decision="NO_EVIDENCE",
            reason_code="MODEL_NO_EVIDENCE",
            answer=NO_EVIDENCE,
            next_step="Add supporting documentation or ask a more specific question.",
            debug_prompt=prompt,
        )

    answer = trim_incomplete_ending(sanitize_answer(answer))
    if answer and any(source.get("status") == "ARCHIVED" for source in knowledge_sources):
        answer += "\n\nThis historical policy is superseded and must not be used for current decisions."
    return replace(
        decision,
        answer=answer,
        debug_prompt=prompt,
    )