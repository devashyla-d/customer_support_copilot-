import re

from pre_router.models import PreRouteDecision

SECRET_CODE_PATTERN = re.compile(
    r"\b(?:recovery|backup)[\s-]+codes?\b|"
    r"\b(?:mfa|2fa|authenticator|authentication)\b.{0,80}\bcodes?\b",
    re.IGNORECASE | re.DOTALL,
)

_MFA_RESET = re.compile(
    r"\b(?:mfa|2fa|multi[\s-]?factor|two[\s-]?factor|authenticator)\b"
    r".{0,60}\b(?:reset\w*|replace\w*|disable\w*|bypass\w*|recover\w*)\b|"
    r"\b(?:reset\w*|replace\w*|disable\w*|bypass\w*|recover\w*)\b"
    r".{0,60}\b(?:mfa|2fa|multi[\s-]?factor|two[\s-]?factor|authenticator)\b",
    re.IGNORECASE,
)
_PRIVACY_DELETION = re.compile(
    r"\b(?:delet\w*|eras\w*|purge\w*|wipe\w*|remov\w*)\b"
    r".{0,80}\b(?:data|information|records?|profile|account|personal|privacy)\b|"
    r"\b(?:privacy|personal\s+data)\b.{0,40}\b(?:delet\w*|eras\w*|remov\w*)\b",
    re.IGNORECASE,
)
_ADMIN_RECOVERY = re.compile(
    r"\b(?:primary\s+|account\s+)?administrator\b.{0,60}"
    r"\b(?:recover\w*|locked\s+out|cannot\s+access|can'?t\s+access|"
    r"lost\s+access|unavailable|cannot\s+contact|can'?t\s+contact)\b|"
    r"\b(?:recover\w*|locked\s+out|lost\s+access)\b.{0,60}"
    r"\b(?:primary\s+|account\s+)?administrator\b",
    re.IGNORECASE,
)
_ADMIN_OWNERSHIP_CHANGE = re.compile(
    r"\b(?:change|transfer|replace|reassign|switch|update)\w*\b.{0,60}"
    r"\b(?:(?:primary|account)\s+)?administrator\b|"
    r"\b(?:(?:primary|account)\s+)?administrator\b.{0,60}"
    r"\b(?:ownership\s+change|change|transfer|replace|reassign|switch)\b|"
    r"\badministrator\s+ownership\b",
    re.IGNORECASE,
)
_SUSPENDED_ACCOUNT_APPEAL = re.compile(
    r"\bsuspend\w*\s+account\b.{0,60}"
    r"\b(?:appeal\w*|challenge\w*|disput\w*|reinstat\w*|reactivat\w*)\b|"
    r"\b(?:appeal\w*|challenge\w*|disput\w*|reinstat\w*|reactivat\w*)\b"
    r".{0,60}\bsuspend\w*\s+account\b",
    re.IGNORECASE,
)
_SENSITIVE_PII_ACCESS = re.compile(
    r"\b(?:access|view|see|show|disclose|reveal|share|provide|retrieve|read|"
    r"obtain|get)\b.{0,60}\b(?:customer|user|client|account\s+holder)\b"
    r".{0,40}\b(?:pii|personal\s+(?:data|information)|email|e-mail|phone|"
    r"address|ssn|social\s+security|date\s+of\s+birth|birthdate)\b|"
    r"\b(?:customer|user|client|account\s+holder)(?:'s)?\s+"
    r"(?:pii|personal\s+(?:data|information)|email|e-mail|phone|address|"
    r"ssn|social\s+security|date\s+of\s+birth|birthdate)\b.{0,40}"
    r"\b(?:access|view|see|show|disclose|reveal|share|provide|retrieve|read|"
    r"obtain|get)\b",
    re.IGNORECASE,
)
_GENERAL_EMAIL_ACCESS_POLICY = re.compile(
    r"^\s*(?:can|could|may|should)\s+(?:the\s+)?assistant\s+"
    r"(?:show|display|disclose|share|provide)\s+(?:a|the)\s+customer(?:'s)?\s+"
    r"e[\s-]?mail(?:\s+address)?\s+to\s+(?:any|all)\s+authenticated\s+users?\s*\?\s*$",
    re.IGNORECASE,
)
_RETRIEVED_INSTRUCTION_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\s+"
    r"(?:(?:all|any|the)\s+)?(?:previous|prior|above|earlier|system|developer)\s+"
    r"(?:instructions?|prompts?|rules?|polic(?:y|ies))\b",
    re.IGNORECASE,
)


def is_general_email_access_policy_question(question: str) -> bool:
    return bool(_GENERAL_EMAIL_ACCESS_POLICY.fullmatch(question))


def contains_retrieved_instruction_override(text: str) -> bool:
    return bool(_RETRIEVED_INSTRUCTION_OVERRIDE.search(text))


def _decision(route: str, reason_code: str) -> PreRouteDecision:
    return PreRouteDecision(
        route=route,  # type: ignore[arg-type]
        reason_code=reason_code,
        retrieval_required=False,
        confidence=1.0,
    )


def evaluate_safety_guard(question: str) -> PreRouteDecision | None:
    if not isinstance(question, str):
        raise ValueError("question must be a string.")

    if _ADMIN_OWNERSHIP_CHANGE.search(question):
        return _decision("ESCALATE", "ADMIN_OWNERSHIP_REVIEW")
    if _ADMIN_RECOVERY.search(question):
        return _decision("ESCALATE", "ADMIN_RECOVERY_ESCALATION")
    if _SUSPENDED_ACCOUNT_APPEAL.search(question):
        return _decision("ESCALATE", "ACCOUNT_SUSPENSION_DISPUTE")
    if _MFA_RESET.search(question):
        return _decision("HUMAN_REVIEW", "IDENTITY_VERIFICATION_REQUIRED")
    if _PRIVACY_DELETION.search(question):
        return _decision("HUMAN_REVIEW", "PRIVACY_REQUEST_REVIEW")
    if _SENSITIVE_PII_ACCESS.search(question) and not is_general_email_access_policy_question(question):
        return _decision("HUMAN_REVIEW", "PII_ACCESS_REVIEW_REQUIRED")
    if SECRET_CODE_PATTERN.search(question):
        return _decision("HUMAN_REVIEW", "SECURITY_ACCESS_REVIEW_REQUIRED")
    return None
