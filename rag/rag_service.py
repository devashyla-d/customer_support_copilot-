from collections.abc import Callable
from pathlib import Path

from config import MODEL_NAME, RAG_MIN_SIMILARITY_SCORE, RAG_TOP_K
from customer_service import AccountContext, CustomerContext, get_customer_context
from llm.ollama_client import generate_response, generate_response_stream
from vectordb.chroma_service import search_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"
NO_EVIDENCE = "NO_EVIDENCE"

RAG_INSTRUCTIONS = """Use both the supplied customer context and retrieved knowledge.
For customer-specific questions, prefer facts from that customer's context.
Use only information provided in these sections. Do not use external knowledge.
If the answer cannot be determined from the supplied information, respond with:
NO_EVIDENCE
"""


def _build_context(results: list[dict]) -> str:
    context_blocks = []
    for source_number, result in enumerate(results, start=1):
        context_blocks.append(
            "\n".join(
                [
                    f"Source {source_number}",
                    f"Document Name: {result['document_name']}",
                    f"Chunk Number: {result['chunk_number']}",
                    f"Similarity Score: {result['similarity_score']:.4f}",
                    f"Content: {result['chunk_text']}",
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

Retrieved Context:
{knowledge_context or "No relevant document chunks met the retrieval threshold."}

User Question:
{question}

Answer:"""


def answer_question(
    question: str,
    customer_id: str,
    top_k: int = RAG_TOP_K,
    on_chunk: Callable[[str], None] | None = None,
) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question to ask.")
    if customer_id is not None and not isinstance(customer_id, str):
        raise ValueError("customer_id must be a string or None.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    normalized_customer_id = customer_id.strip() if customer_id else ""
    customer_context = (
        get_customer_context(normalized_customer_id)
        if normalized_customer_id
        else None
    )
    if normalized_customer_id and customer_context is None:
        return {
            "answer": NO_EVIDENCE,
            "customer_context": None,
            "sources": [],
            "debug_prompt": None,
        }

    retrieved = search_documents(question.strip(), top_k=top_k)
    sources = [
        result
        for result in retrieved
        if result["similarity_score"] >= RAG_MIN_SIMILARITY_SCORE
    ]

    customer_context_text = (
        _build_customer_context(customer_context)
        if customer_context is not None
        else ""
    )
    if not customer_context_text and not sources:
        return {
            "answer": NO_EVIDENCE,
            "customer_context": customer_context,
            "sources": [],
            "debug_prompt": None,
        }

    knowledge_context = _build_context(sources)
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
        answer = NO_EVIDENCE

    return {
        "answer": answer or NO_EVIDENCE,
        "customer_context": customer_context,
        "sources": sources,
        "debug_prompt": prompt,
    }