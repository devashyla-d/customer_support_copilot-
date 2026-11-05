import unittest
from unittest.mock import patch

import rag.rag_service as rag_service


def make_source():
    return {
        "chunk_id": "policy::chunk-0001",
        "document_name": "refund-policy.pdf",
        "chunk_number": 1,
        "chunk_text": "Refund terms are listed in the policy.",
        "similarity_score": 0.8,
    }


class RagDecisionRoutingTests(unittest.TestCase):
    def test_phi3_is_called_for_respond(self):
        with patch.object(rag_service, "get_customer_context", return_value=None), patch.object(
            rag_service, "search_documents", return_value=[make_source()]
        ), patch.object(
            rag_service, "generate_response", return_value="Policy answer"
        ) as generate:
            result = rag_service.answer_question(
                "What refund policies are available?",
                customer_id=None,
            )

        self.assertEqual(result.decision, "RESPOND")
        generate.assert_called_once()

    def test_phi3_is_not_called_for_non_respond_decisions(self):
        cases = [
            ("Can this customer receive a refund?", None, [make_source()], "CLARIFY"),
            ("What is the moon made of?", None, [], "NO_EVIDENCE"),
            ("Please escalate this issue", None, [], "ESCALATE"),
        ]
        for question, customer_id, sources, expected_decision in cases:
            with self.subTest(decision=expected_decision), patch.object(
                rag_service, "get_customer_context", return_value=None
            ), patch.object(
                rag_service, "search_documents", return_value=sources
            ), patch.object(
                rag_service,
                "generate_response",
                side_effect=AssertionError("Phi3 must only run for RESPOND"),
            ), patch.object(
                rag_service,
                "generate_response_stream",
                side_effect=AssertionError("Phi3 must only run for RESPOND"),
            ):
                result = rag_service.answer_question(question, customer_id=customer_id)
            self.assertEqual(result.decision, expected_decision)


if __name__ == "__main__":
    unittest.main()