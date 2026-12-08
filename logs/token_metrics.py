from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Literal, ParamSpec
from uuid import uuid4

import config
from decision_engine.decision_service import DecisionResult


LOG_DIRECTORY = (
    Path(os.environ["COPILOT_LOG_DIR"])
    if "COPILOT_LOG_DIR" in os.environ
    else Path(__file__).resolve().parent
)
TOKEN_METRICS_FILE = LOG_DIRECTORY / "token_metrics.jsonl"
OLLAMA_METRIC_FIELDS = (
    "prompt_eval_count", "eval_count", "total_duration",
    "prompt_eval_duration", "eval_duration", "load_duration",
)


@dataclass
class _Stage:
    calls: int = 0
    latency_ms: float = 0.0
    active_started_at: float | None = None
    values: dict[str, int | None] = field(
        default_factory=lambda: {key: 0 for key in OLLAMA_METRIC_FIELDS}
    )


@dataclass
class _Request:
    request_id: str
    timestamp: str
    routing_mode: str
    started_at: float
    pre_router: _Stage = field(default_factory=_Stage)
    generation: _Stage = field(default_factory=_Stage)
    pre_router_outcome: str | None = None
    effective_route: str | None = None
    fallback_used: bool = False
    retrieval_executed: bool = False
    retrieval_latency_ms: float = 0.0
    cache_status: Literal["HIT", "MISS", "BYPASS"] = "BYPASS"


_current_request: ContextVar[_Request | None] = ContextVar("token_metrics_request", default=None)
_last_request_id: ContextVar[str | None] = ContextVar("token_metrics_last_request_id", default=None)
_last_request_summary: ContextVar[dict | None] = ContextVar("token_metrics_last_summary", default=None)
P = ParamSpec("P")


def collect_ollama_metrics(response: dict, target: dict) -> None:
    target.update({key: response[key] for key in OLLAMA_METRIC_FIELDS if key in response})


@contextmanager
def track_llm_call(stage_name: Literal["pre_router", "generation"]) -> Generator[dict, None, None]:
    request = _current_request.get()
    observed: dict = {}
    started_at = time.perf_counter()
    stage = None
    previous_values = None
    if request is not None:
        stage = request.pre_router if stage_name == "pre_router" else request.generation
        previous_values = stage.values.copy()
        stage.calls += 1
        stage.active_started_at = started_at
        stage.values = {key: None for key in OLLAMA_METRIC_FIELDS}
    try:
        yield observed
    finally:
        if stage is not None and previous_values is not None:
            stage.latency_ms += (time.perf_counter() - started_at) * 1000
            stage.active_started_at = None
            for key in OLLAMA_METRIC_FIELDS:
                value = observed.get(key)
                previous = previous_values[key]
                stage.values[key] = (
                    previous + value
                    if previous is not None and type(value) is int and value >= 0
                    else None
                )


@contextmanager
def track_retrieval(*, executed: bool = True) -> Generator[None, None, None]:
    request = _current_request.get()
    started_at = time.perf_counter()
    if request is not None and executed:
        request.retrieval_executed = True
    try:
        yield
    finally:
        if request is not None:
            request.retrieval_latency_ms += (time.perf_counter() - started_at) * 1000


def record_cache_status(status: Literal["HIT", "MISS", "BYPASS"]) -> None:
    request = _current_request.get()
    if request is not None:
        request.cache_status = status


def record_router_outcome(route: str, reason_code: str, *, model_output: bool = False) -> None:
    request = _current_request.get()
    if request is not None:
        if model_output:
            request.pre_router_outcome = route
        else:
            request.effective_route = route
            if request.pre_router_outcome is None:
                request.pre_router_outcome = route
        request.fallback_used = request.fallback_used or reason_code.startswith("PRE_ROUTER_")


def consume_request_id() -> str | None:
    request_id = _last_request_id.get()
    _last_request_id.set(None)
    return request_id


def consume_request_summary() -> dict | None:
    summary = _last_request_summary.get()
    _last_request_summary.set(None)
    return summary


def _append_record(record: dict) -> None:
    TOKEN_METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TOKEN_METRICS_FILE.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record) + "\n")


def log_decision_link(timestamp: str, decision: str) -> None:
    request_id = consume_request_id()
    if request_id is not None:
        _append_record({
            "record_type": "decision_log_link",
            "request_id": request_id,
            "decision_log_timestamp": timestamp,
            "decision": decision,
        })


def _stage_total(stage: _Stage) -> int | None:
    prompt = stage.values["prompt_eval_count"]
    completion = stage.values["eval_count"]
    return prompt + completion if prompt is not None and completion is not None else None


def _write_summary(request: _Request, decision: str | None) -> dict:
    pre_total = _stage_total(request.pre_router)
    generation_total = _stage_total(request.generation)
    finished_at = time.perf_counter()

    def stage_latency(stage: _Stage) -> float:
        active = (finished_at - stage.active_started_at) * 1000 if stage.active_started_at is not None else 0
        return round(stage.latency_ms + active, 3)

    record = {
        "record_type": "request_summary",
        "request_id": request.request_id,
        "timestamp": request.timestamp,
        "model": config.MODEL_NAME,
        "routing_mode": request.routing_mode,
        "pre_router_outcome": request.pre_router_outcome,
        "effective_route": request.effective_route,
        "retrieval_executed": request.retrieval_executed,
        "cache_status": request.cache_status,
        "fallback_used": request.fallback_used,
        "final_decision": decision,
        "pre_router_llm_calls": request.pre_router.calls,
        "generation_llm_calls": request.generation.calls,
        "pre_router_prompt_tokens": request.pre_router.values["prompt_eval_count"],
        "pre_router_completion_tokens": request.pre_router.values["eval_count"],
        "pre_router_total_tokens": pre_total,
        "generation_prompt_tokens": request.generation.values["prompt_eval_count"],
        "generation_completion_tokens": request.generation.values["eval_count"],
        "generation_total_tokens": generation_total,
        "total_llm_tokens": (
            pre_total + generation_total
            if pre_total is not None and generation_total is not None else None
        ),
        "pre_router_latency_ms": stage_latency(request.pre_router),
        "retrieval_latency_ms": round(request.retrieval_latency_ms, 3),
        "generation_latency_ms": stage_latency(request.generation),
        "total_request_latency_ms": round((finished_at - request.started_at) * 1000, 3),
        "pre_router_ollama_durations_ns": {
            key: request.pre_router.values[key] for key in OLLAMA_METRIC_FIELDS[2:]
        },
        "generation_ollama_durations_ns": {
            key: request.generation.values[key] for key in OLLAMA_METRIC_FIELDS[2:]
        },
    }
    _append_record(record)
    return record


def track_request(function: Callable[P, DecisionResult]) -> Callable[P, DecisionResult]:
    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> DecisionResult:
        request = _Request(
            request_id=str(uuid4()),
            timestamp=datetime.now().astimezone().isoformat(),
            routing_mode="hybrid" if config.ENABLE_LLM_PRE_ROUTER else "baseline",
            started_at=time.perf_counter(),
        )
        _last_request_id.set(None)
        _last_request_summary.set(None)
        token = _current_request.set(request)
        result = None
        try:
            result = function(*args, **kwargs)
            return result
        finally:
            try:
                summary = _write_summary(request, result.decision if result is not None else None)
                if result is not None:
                    _last_request_summary.set(summary)
            finally:
                _current_request.reset(token)
                if result is not None:
                    _last_request_id.set(request.request_id)

    return wrapped
