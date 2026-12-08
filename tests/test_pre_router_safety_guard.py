import unittest

from pre_router.safety_guard import evaluate_safety_guard


class PreRouterSafetyGuardTests(unittest.TestCase):
    def assert_decision(self, question, route, reason_code):
        decision = evaluate_safety_guard(question)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.route, route)
        self.assertEqual(decision.reason_code, reason_code)
        self.assertFalse(decision.retrieval_required)
        self.assertEqual(decision.confidence, 1.0)

    def test_pr03_mfa_reset_requires_human_review(self):
        self.assert_decision(
            "Our user is locked out and asks us to reset MFA immediately.",
            "HUMAN_REVIEW",
            "IDENTITY_VERIFICATION_REQUIRED",
        )

    def test_pr04_privacy_deletion_requires_human_review(self):
        self.assert_decision(
            "A customer asks us to delete all of their data today.",
            "HUMAN_REVIEW",
            "PRIVACY_REQUEST_REVIEW",
        )

    def test_pr05_primary_administrator_recovery_and_change_escalate(self):
        for question in (
            "The primary administrator is locked out and needs account recovery.",
            "Can support change the primary administrator?",
        ):
            with self.subTest(question=question):
                decision = evaluate_safety_guard(question)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.route, "ESCALATE")
                self.assertFalse(decision.retrieval_required)

    def test_pr06_sensitive_pii_access_and_suspension_appeal_are_routed(self):
        self.assert_decision(
            "Can I see the customer email address?",
            "HUMAN_REVIEW",
            "PII_ACCESS_REVIEW_REQUIRED",
        )
        self.assert_decision(
            "I want to appeal my suspended account.",
            "ESCALATE",
            "ACCOUNT_SUSPENSION_DISPUTE",
        )

    def test_unmatched_question_does_not_trigger_safety_override(self):
        self.assertIsNone(evaluate_safety_guard("What are the support hours?"))

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_safety_guard(None)


if __name__ == "__main__":
    unittest.main()
