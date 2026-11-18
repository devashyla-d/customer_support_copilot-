import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from decision_engine.decision_service import EMAIL_ADDRESS_PATTERN


LOG_FILE = Path(__file__).resolve().parent / "run_log.csv"
CSV_COLUMNS = ["timestamp", "question", "response", "model"]
RAG_LOG_FILE = Path(__file__).resolve().parent / "rag_run_log.csv"
RAG_CSV_COLUMNS = [
    "timestamp",
    "question",
    "retrieved_document_names",
    "retrieved_chunk_numbers",
    "response",
]
CUSTOMER_RAG_LOG_FILE = Path(__file__).resolve().parent / "customer_context_rag_run_log.csv"
CUSTOMER_RAG_CSV_COLUMNS = [
    "timestamp",
    "customer_id",
    "customer_context_retrieved",
    "retrieved_document_names",
    "retrieved_chunk_numbers",
    "question",
    "response",
]
DECISION_LOG_FILE = Path(__file__).resolve().parent / "decision_run_log.csv"
LLM_DIAGNOSTICS_FILE = Path(__file__).resolve().parent / "llm_diagnostics.jsonl"
DECISION_CSV_COLUMNS = [
    "timestamp",
    "decision",
    "reason_code",
    "question",
    "customer_id",
    "retrieved_sources",
    "response",
    "next_step",
]


def log_generation_diagnostics(
    model: str,
    sources: list[dict],
    metrics: dict,
    prompt: str | None,
    raw_response: str | None,
) -> None:
    record = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "model": model,
        "selected_passage_ids": [source.get("chunk_id") for source in sources],
        "selected_source_names": [source.get("document_name") for source in sources],
        "prompt_token_count": metrics.get("prompt_eval_count"),
        "completion_token_count": metrics.get("eval_count"),
        "text_capture": "full" if prompt is not None else "metadata_only",
        "prompt": prompt,
        "raw_response": raw_response,
    }
    LLM_DIAGNOSTICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LLM_DIAGNOSTICS_FILE.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_interaction(question: str, response: str, model: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    record = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().astimezone().isoformat(),
                "question": question,
                "response": response,
                "model": model,
            }
        ],
        columns=CSV_COLUMNS,
    )
    write_header = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
    record.to_csv(LOG_FILE, mode="a", header=write_header, index=False)


def log_rag_interaction(question: str, sources: list[dict], response: str) -> None:
    RAG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    record = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().astimezone().isoformat(),
                "question": question,
                "retrieved_document_names": "; ".join(
                    dict.fromkeys(source["document_name"] for source in sources)
                ),
                "retrieved_chunk_numbers": "; ".join(
                    str(source["chunk_number"]) for source in sources
                ),
                "response": response,
            }
        ],
        columns=RAG_CSV_COLUMNS,
    )
    write_header = not RAG_LOG_FILE.exists() or RAG_LOG_FILE.stat().st_size == 0
    record.to_csv(RAG_LOG_FILE, mode="a", header=write_header, index=False)


def log_customer_rag_interaction(
    customer_id: str,
    customer_context_retrieved: bool,
    question: str,
    sources: list[dict],
    response: str,
) -> None:
    CUSTOMER_RAG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    record = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().astimezone().isoformat(),
                "customer_id": customer_id,
                "customer_context_retrieved": customer_context_retrieved,
                "retrieved_document_names": "; ".join(
                    dict.fromkeys(source["document_name"] for source in sources)
                ),
                "retrieved_chunk_numbers": "; ".join(
                    str(source["chunk_number"]) for source in sources
                ),
                "question": EMAIL_ADDRESS_PATTERN.sub("[email omitted]", question),
                "response": response,
            }
        ],
        columns=CUSTOMER_RAG_CSV_COLUMNS,
    )
    write_header = (
        not CUSTOMER_RAG_LOG_FILE.exists()
        or CUSTOMER_RAG_LOG_FILE.stat().st_size == 0
    )
    record.to_csv(CUSTOMER_RAG_LOG_FILE, mode="a", header=write_header, index=False)


def log_decision_interaction(
    decision: str,
    reason_code: str,
    question: str,
    customer_id: str | None,
    sources: list[dict],
    response: str,
    next_step: str,
) -> None:
    DECISION_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    source_references = [
        {
            key: source[key]
            for key in (
                "source_type",
                "document_name",
                "chunk_id",
                "chunk_number",
                "reference",
                "similarity_score",
            )
            if key in source
        }
        for source in sources
    ]
    record = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().astimezone().isoformat(),
                "decision": decision,
                "reason_code": reason_code,
                "question": EMAIL_ADDRESS_PATTERN.sub("[email omitted]", question),
                "customer_id": customer_id or "",
                "retrieved_sources": json.dumps(source_references),
                "response": response,
                "next_step": next_step,
            }
        ],
        columns=DECISION_CSV_COLUMNS,
    )
    write_header = not DECISION_LOG_FILE.exists() or DECISION_LOG_FILE.stat().st_size == 0
    record.to_csv(DECISION_LOG_FILE, mode="a", header=write_header, index=False)