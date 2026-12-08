import json
import math
from typing import cast

from pre_router.models import PreRoute, PreRouteDecision

ALLOWED_ROUTES = frozenset({"RETRIEVE", "CLARIFY", "ESCALATE", "HUMAN_REVIEW"})
PROHIBITED_ROUTES = frozenset({"RESPOND", "NO_EVIDENCE"})
_EXPECTED_FIELDS = frozenset(
    {"route", "reason_code", "retrieval_required", "confidence"}
)


def validate_route(value: object) -> PreRoute:
    if not isinstance(value, str):
        raise ValueError("route must be a string.")
    if value in PROHIBITED_ROUTES:
        raise ValueError(f"{value} is not an allowed pre-router route.")
    if value not in ALLOWED_ROUTES:
        raise ValueError(f"Unknown pre-router route: {value!r}.")
    return cast(PreRoute, value)


def validate_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a number between 0 and 1.")
    if not 0 <= value <= 1:
        raise ValueError("confidence must be a finite number between 0 and 1.")
    confidence = float(value)
    if not math.isfinite(confidence):
        raise ValueError("confidence must be a finite number between 0 and 1.")
    return confidence


def validate_pre_router_json(value: str) -> PreRouteDecision:
    if not isinstance(value, str):
        raise ValueError("Pre-router output must be a JSON string.")
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError("Pre-router output must contain valid JSON.") from error
    if not isinstance(payload, dict):
        raise ValueError("Pre-router JSON must be an object.")
    if payload.keys() != _EXPECTED_FIELDS:
        raise ValueError(
            "Pre-router JSON must contain exactly: "
            "route, reason_code, retrieval_required, confidence."
        )

    reason_code = payload["reason_code"]
    if not isinstance(reason_code, str) or not reason_code.strip():
        raise ValueError("reason_code must be a non-empty string.")
    retrieval_required = payload["retrieval_required"]
    if not isinstance(retrieval_required, bool):
        raise ValueError("retrieval_required must be a boolean.")
    route = validate_route(payload["route"])
    if retrieval_required != (route == "RETRIEVE"):
        raise ValueError("retrieval_required must be true only for RETRIEVE.")

    return PreRouteDecision(
        route=route,
        reason_code=reason_code,
        retrieval_required=retrieval_required,
        confidence=validate_confidence(payload["confidence"]),
    )
