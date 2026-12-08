from dataclasses import dataclass
from typing import Literal


PreRoute = Literal["RETRIEVE", "CLARIFY", "ESCALATE", "HUMAN_REVIEW"]


@dataclass(frozen=True)
class PreRouteDecision:
    route: PreRoute
    reason_code: str
    retrieval_required: bool
    confidence: float
