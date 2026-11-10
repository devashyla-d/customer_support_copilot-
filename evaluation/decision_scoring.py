"""Compare Golden Question labels with the application's decision states."""

_DECISIONS = frozenset({"RESPOND", "CLARIFY", "ESCALATE", "HUMAN_REVIEW", "NO_EVIDENCE"})


def decisions_match(expected: str, actual: str) -> bool:
    """Treat the dataset's HUMAN_APPROVAL as the internal HUMAN_REVIEW state."""
    expected_label = expected.strip().upper()
    actual_label = actual.strip().upper()
    if expected_label == "HUMAN_APPROVAL":
        expected_label = "HUMAN_REVIEW"
    if expected_label not in _DECISIONS:
        raise ValueError(f"Unknown expected decision: {expected!r}")
    if actual_label not in _DECISIONS:
        raise ValueError(f"Unknown internal decision: {actual!r}")
    return expected_label == actual_label
