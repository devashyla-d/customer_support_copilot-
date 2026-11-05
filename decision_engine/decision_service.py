import re
from dataclasses import dataclass, field
from typing import Literal

from customer_service import CustomerContext


DecisionName = Literal["RESPOND", "CLARIFY", "ESCALATE", "HUMAN_REVIEW", "NO_EVIDENCE"]
NO_EVIDENCE = "NO_EVIDENCE"


@dataclass(frozen=True)
class DecisionResult:
    decision: DecisionName
    reason_code: str
    answer: str
    sources: list[dict]
    next_step: str
    customer_context: CustomerContext | None = None
    knowledge_sources: list[dict] = field(default_factory=list)
    debug_prompt: str | None = None


def _customer_specific_question(question: str) -> bool:
    normalized = question.casefold()
    reference_patterns = (
        r"\b(?:this|that|my|our|their)\s+(?:customer|account|ticket|subscription|plan|refund|order|case)\b",
        r"\bfor\s+(?:this|that|my|our|their)\s+(?:customer|account|ticket|subscription|plan|refund|order|case)\b",
        r"\b(?:can|could|should|do|does|is|are)\s+(?:i|we)\b.{0,50}\b(?:account|refund|ticket|subscription|plan|order)\b",
    )
    return any(re.search(pattern, normalized) for pattern in reference_patterns)


def _ambiguous_question(question: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s']", "", question.casefold()).strip()
    vague_requests = {
        "help",
        "please help",
        "what about it",
        "what about that",
        "tell me more",
        "can you help",
    }
    return normalized in vague_requests or len(normalized.split()) <= 2


def _escalation_reason(
    question: str,
    customer_context: CustomerContext | None,
) -> str | None:
    normalized = question.casefold()
    explicit_requests = (
        "please escalate",
        "escalate this",
        "escalate my",
        "escalate the",
        "speak to a manager",
        "speak with a manager",
        "talk to a manager",
        "speak to a supervisor",
        "speak with a supervisor",
        "talk to a supervisor",
        "file a formal complaint",
        "file a complaint",
        "escalation-related dispute",
        "escalation related dispute",
        "dispute escalation",
    )
    if any(phrase in normalized for phrase in explicit_requests):
        return "ESCALATION_REQUESTED"

    suspension_status = customer_context is not None and any(
        (account.account_status or "").casefold() == "suspended"
        for account in customer_context.accounts
    )
    mentions_suspension = bool(
        re.search(r"\b(?:suspend(?:ed|sion)?|deactivat(?:ed|ion))\b", normalized)
    )
    dispute_terms = (
        "dispute",
        "appeal",
        "wrongfully",
        "wrongly",
        "by mistake",
        "in error",
        "reinstate",
        "reactivate",
        "restore access",
    )
    if (mentions_suspension or suspension_status) and any(
        term in normalized for term in dispute_terms
    ):
        return "ACCOUNT_SUSPENSION_DISPUTE"
    return None


def _has_conflicting_refund_claims(sources: list[dict]) -> bool:
    positive_claims = (
        r"\brefunds?\b.{0,80}\b(?:available|allowed|permitted|eligible|approved)\b",
        r"\b(?:eligible|approved)\b.{0,40}\brefunds?\b",
    )
    negative_claims = (
        r"\brefunds?\b.{0,80}\b(?:not available|not allowed|not permitted|ineligible|denied|prohibited|non-refundable)\b",
        r"\bnot eligible\b.{0,40}\brefunds?\b",
    )
    texts = [str(source.get("chunk_text", "")).casefold() for source in sources]
    has_positive = any(
        re.search(pattern, text) for pattern in positive_claims for text in texts
    )
    has_negative = any(
        re.search(pattern, text) for pattern in negative_claims for text in texts
    )
    return has_positive and has_negative


def _human_review_reason(
    question: str,
    customer_context: CustomerContext | None,
    knowledge_sources: list[dict],
) -> str | None:
    normalized = question.casefold()
    if _has_conflicting_refund_claims(knowledge_sources):
        return "CONFLICTING_EVIDENCE"

    if any(term in normalized for term in ("conflicting sources", "sources conflict", "contradictory evidence")):
        return "CONFLICTING_EVIDENCE"

    contract_exception = any(
        phrase in normalized
        for phrase in (
            "contract-specific exception",
            "contract specific exception",
            "contract-specific edge case",
            "exception to the contract",
            "override the contract",
            "override contract terms",
        )
    )
    if not contract_exception and customer_context is not None:
        has_contract_policy = any(
            "contract-specific" in (account.refund_policy_type or "").casefold()
            for account in customer_context.accounts
        )
        asks_for_exception = any(
            term in normalized for term in ("exception", "override", "waive", "special case", "deviate")
        )
        contract_exception = has_contract_policy and asks_for_exception
    if contract_exception:
        return "CONTRACT_EXCEPTION_REVIEW"

    sensitive_terms = (
        "legal action",
        "lawsuit",
        "attorney",
        "lawyer",
        "fraud",
        "identity theft",
        "data breach",
        "security incident",
        "regulatory complaint",
        "chargeback",
    )
    if any(term in normalized for term in sensitive_terms):
        return "SENSITIVE_HIGH_IMPACT_CASE"
    return None


def _customer_context_is_relevant(question: str) -> bool:
    normalized = question.casefold()
    context_topics = (
        "customer",
        "account",
        "refund",
        "return",
        "sla",
        "support",
        "product",
        "plan",
        "subscription",
        "renewal",
        "billing",
        "price",
        "seat",
        "entitlement",
        "ticket",
        "case",
        "region",
        "status",
    )
    return _customer_specific_question(question) or any(
        re.search(rf"\b{re.escape(topic)}\b", normalized) for topic in context_topics
    )


def _structured_sources(
    question: str,
    customer_context: CustomerContext | None,
) -> list[dict]:
    if customer_context is None or not _customer_context_is_relevant(question):
        return []

    references = [f"Customer {customer_context.customer_id}"]
    references.extend(f"Account {account.account_id}" for account in customer_context.accounts)
    if any(term in question.casefold() for term in ("ticket", "case", "issue", "incident")):
        references.extend(f"Ticket {ticket.ticket_id}" for ticket in customer_context.tickets)

    return [
        {
            "source_type": "customer_context",
            "document_name": "Customer Context (SQLite)",
            "reference": reference,
        }
        for reference in references
    ]


def _result(
    decision: DecisionName,
    reason_code: str,
    answer: str,
    next_step: str,
    customer_context: CustomerContext | None,
    knowledge_sources: list[dict],
    structured_sources: list[dict],
) -> DecisionResult:
    return DecisionResult(
        decision=decision,
        reason_code=reason_code,
        answer=answer,
        sources=[*structured_sources, *knowledge_sources],
        next_step=next_step,
        customer_context=customer_context,
        knowledge_sources=knowledge_sources,
    )


def evaluate_request(
    question: str,
    customer_id: str | None,
    customer_context: CustomerContext | None,
    knowledge_sources: list[dict],
) -> DecisionResult:
    normalized_customer_id = customer_id.strip() if customer_id else ""
    structured_sources = _structured_sources(question, customer_context)
    normalized_knowledge_sources = [
        {**source, "source_type": source.get("source_type", "knowledge_document")}
        for source in knowledge_sources
    ]
    all_sources = [*structured_sources, *normalized_knowledge_sources]

    # Priority 1: explicit escalation and suspended-account disputes.
    escalation_reason = _escalation_reason(question, customer_context)
    if escalation_reason:
        return _result(
            "ESCALATE",
            escalation_reason,
            "This request requires support escalation. No account action has been taken.",
            "Route this case to the support escalation queue.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )

    # Priority 2: conflicting evidence, contract exceptions, and sensitive cases.
    human_review_reason = _human_review_reason(
        question,
        customer_context,
        knowledge_sources,
    )
    if human_review_reason:
        return _result(
            "HUMAN_REVIEW",
            human_review_reason,
            "This request needs manual review before a definitive answer can be given.",
            "Have a support agent review the evidence and customer details.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )

    # Priority 3: request is customer-specific but its required identifier/context is missing.
    customer_specific = _customer_specific_question(question)
    if customer_specific and not normalized_customer_id:
        return _result(
            "CLARIFY",
            "MISSING_CUSTOMER_ID",
            "A Customer ID is required to answer this customer-specific question.",
            "Please provide a Customer ID.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )
    if customer_specific and customer_context is None:
        return _result(
            "CLARIFY",
            "CUSTOMER_NOT_FOUND",
            "I could not find a customer matching that ID.",
            "Check the Customer ID and try again.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )
    if _ambiguous_question(question):
        return _result(
            "CLARIFY",
            "AMBIGUOUS_REQUEST",
            "I need a little more detail to answer accurately.",
            "Please clarify what product, account, or support issue you mean.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )

    # Priority 4: neither retrieved documents nor relevant customer records support an answer.
    if not all_sources:
        return _result(
            "NO_EVIDENCE",
            "NO_SUPPORTING_EVIDENCE",
            "NO_EVIDENCE",
            "Try rephrasing the question or add approved supporting documentation.",
            customer_context,
            normalized_knowledge_sources,
            structured_sources,
        )

    # Priority 5: sufficient evidence is available; the RAG service may now call Phi3.
    return _result(
        "RESPOND",
        "EVIDENCE_SUPPORTED",
        "",
        "Review the answer and its supporting sources.",
        customer_context,
        normalized_knowledge_sources,
        structured_sources,
    )