import unittest
from types import SimpleNamespace

from decision_engine.decision_service import DecisionResult, evaluate_request


def make_customer_context(
    account_status: str = "Active",
    refund_policy_type: str = "Standard",
) -> SimpleNamespace:
    account = SimpleNamespace(
        account_id="A0001",
        account_status=account_status,
        refund_policy_type=refund_policy_type,
    )
    return SimpleNamespace(
        customer_id="C0001",
        accounts=[account],
        tickets=[],
    )


def make_source(chunk_text: str = "Refunds are described in the policy.") -> dict:
    return {
        "source_type": "knowledge_document",
        "chunk_id": "policy::chunk-0001",
        "document_name": "refund-policy.pdf",
        "chunk_number": 1,
        "chunk_text": chunk_text,
        "similarity_score": 0.8,
    }


class DecisionServiceTests(unittest.TestCase):
    def assert_decision(
        self,
        result: DecisionResult,
        decision: str,
        reason_code: str,
    ) -> None:
        self.assertEqual(result.decision, decision)
        self.assertEqual(result.reason_code, reason_code)
        for field_name in ("decision", "reason_code", "answer", "sources", "next_step"):
            self.assertTrue(hasattr(result, field_name))

    def test_customer_specific_question_without_id_clarifies(self):
        result = evaluate_request(
            "Can this customer receive a refund?",
            None,
            None,
            [make_source()],
        )
        self.assert_decision(result, "CLARIFY", "MISSING_CUSTOMER_ID")
        self.assertEqual(result.sources[0]["chunk_id"], "policy::chunk-0001")

    def test_general_knowledge_question_responds_without_customer_id(self):
        result = evaluate_request(
            "What refund policies are available?",
            None,
            None,
            [make_source()],
        )
        self.assert_decision(result, "RESPOND", "EVIDENCE_SUPPORTED")
        self.assertEqual(result.sources[0]["source_type"], "knowledge_document")

    def test_unsupported_question_returns_no_evidence(self):
        result = evaluate_request("What is the moon made of?", None, None, [])
        self.assert_decision(result, "NO_EVIDENCE", "NO_SUPPORTING_EVIDENCE")
        self.assertEqual(result.answer, "NO_EVIDENCE")

    def test_empty_document_and_identifier_only_record_are_not_evidence(self):
        context = make_customer_context(account_status=None, refund_policy_type=None)
        for sources in ([], [make_source("")], [{**make_source(), "document_name": ""}]):
            with self.subTest(sources=sources):
                result = evaluate_request(
                    "What support applies to this account?", "C0001", context, sources,
                )
                self.assert_decision(result, "NO_EVIDENCE", "NO_SUPPORTING_EVIDENCE")

    def test_structured_record_with_a_field_can_support_response(self):
        result = evaluate_request(
            "What support applies to this account?", "C0001",
            make_customer_context(), [],
        )
        self.assert_decision(result, "RESPOND", "EVIDENCE_SUPPORTED")
        self.assertTrue(any(source["source_type"] == "customer_context" for source in result.sources))

    def test_customer_context_and_document_support_response(self):
        result = evaluate_request(
            "What refund policy applies to this customer?",
            "C0001",
            make_customer_context(),
            [make_source()],
        )
        self.assert_decision(result, "RESPOND", "EVIDENCE_SUPPORTED")
        self.assertEqual(
            [source["source_type"] for source in result.sources],
            ["customer_context", "customer_context", "knowledge_document"],
        )

    def test_escalation_precedes_review_and_clarification(self):
        result = evaluate_request(
            "Please escalate this contract-specific exception.",
            None,
            None,
            [make_source()],
        )
        self.assert_decision(result, "ESCALATE", "ESCALATION_REQUESTED")

    def test_escalation_related_dispute_escalates(self):
        result = evaluate_request("Escalation-related dispute", None, None, [])
        self.assert_decision(result, "ESCALATE", "ESCALATION_REQUESTED")

    def test_suspended_account_appeal_escalates(self):
        result = evaluate_request(
            "I want to appeal my suspended account.",
            None,
            make_customer_context(account_status="Suspended"),
            [make_source()],
        )
        self.assert_decision(result, "ESCALATE", "ACCOUNT_SUSPENSION_DISPUTE")

    def test_contract_exception_requires_human_review(self):
        result = evaluate_request(
            "Can you make a contract-specific exception to this refund?",
            "C0001",
            make_customer_context(refund_policy_type="Contract-specific"),
            [make_source()],
        )
        self.assert_decision(result, "HUMAN_REVIEW", "CONTRACT_REVIEW_REQUIRED")

    def test_conflicting_refund_sources_require_human_review(self):
        sources = [
            make_source("Refunds are available within thirty days."),
            {
                **make_source("Refunds are not available after purchase."),
                "chunk_id": "policy::chunk-0002",
                "chunk_number": 2,
            },
        ]
        result = evaluate_request("What refund rules apply?", None, None, sources)
        self.assert_decision(result, "HUMAN_REVIEW", "CONFLICTING_EVIDENCE")
        self.assertEqual(len(result.sources), 2)


if __name__ == "__main__":
    unittest.main()