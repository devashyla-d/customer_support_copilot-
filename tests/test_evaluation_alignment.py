import csv
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_engine.decision_service import evaluate_request
from evaluation.decision_scoring import decisions_match
from rag.rag_service import answer_question


DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "golden_questions_responses.csv"


class DecisionScoringTests(unittest.TestCase):
    def test_scoring_equivalence_and_mismatches(self):
        for expected, actual, match in (
            ("HUMAN_APPROVAL", "HUMAN_REVIEW", True),
            ("HUMAN_REVIEW", "HUMAN_REVIEW", True),
            (" respond ", "RESPOND", True),
            ("HUMAN_APPROVAL", "RESPOND", False),
            ("CLARIFY", "ESCALATE", False),
        ):
            with self.subTest(expected=expected, actual=actual):
                self.assertEqual(decisions_match(expected, actual), match)

    def test_invalid_decisions_are_rejected(self):
        for expected, actual in (
            ("UNKNOWN", "RESPOND"),
            ("RESPOND", "UNKNOWN"),
            ("HUMAN_APPROVAL", "HUMAN_APPROVAL"),
            ("", "RESPOND"),
        ):
            with self.subTest(expected=expected, actual=actual):
                with self.assertRaises(ValueError):
                    decisions_match(expected, actual)


class GoldenRoutingAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with DATASET.open(encoding="utf-8", newline="") as dataset:
            cls.cases = {row["case_id"]: row for row in csv.DictReader(dataset)}

    def test_g03_g08_g17_route_without_model_generation(self):
        source = {
            "document_name": "policy.pdf",
            "chunk_text": "Approved policy evidence.",
            "similarity_score": 0.9,
        }
        for case_id in ("G03", "G08", "G17"):
            case = self.cases[case_id]
            with self.subTest(case=case_id), patch(
                "rag.rag_service.search_documents", return_value=[source]
            ), patch("rag.rag_service.generate_response") as generate:
                result = answer_question(case["user_question"])
                self.assertTrue(decisions_match(case["expected_decision"], result.decision))
                generate.assert_not_called()
                if case_id == "G08":
                    self.assertEqual(result.reason_code, "PRIVACY_REQUEST_REVIEW")
                    self.assertIn("retention", result.answer)
                    self.assertIn("verification", result.answer)
                if case_id == "G17":
                    self.assertEqual(result.reason_code, "ADMIN_OWNERSHIP_REVIEW")
                    self.assertIn("account ID alone", result.answer)
                    self.assertIn("recovery", result.next_step)

    def test_informational_questions_remain_respond(self):
        source = [{"chunk_text": "Approved policy evidence."}]
        for question in (
            "How should privacy data requests be handled?",
            "What is the policy for a primary administrator change?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    evaluate_request(question, None, None, source).decision, "RESPOND"
                )

    def test_explicit_escalation_has_priority_over_privacy_review(self):
        result = evaluate_request(
            "Please escalate this request to delete my personal data.", None, None, []
        )
        self.assertEqual((result.decision, result.reason_code),
                         ("ESCALATE", "ESCALATION_REQUESTED"))


if __name__ == "__main__":
    unittest.main()
