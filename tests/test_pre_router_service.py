import unittest
from unittest.mock import Mock, patch

import requests

from pre_router.models import PreRouteDecision
from pre_router.pre_router_service import evaluate_pre_route


def model_response(output):
    response = Mock()
    response.json.return_value = {"response": output}
    return response


class PreRouterServiceTests(unittest.TestCase):
    def test_valid_model_json_returns_validated_decision(self):
        with patch(
            "pre_router.pre_router_service.requests.post",
            return_value=model_response(
                '{"route":"CLARIFY","reason_code":"MISSING_ACCOUNT",'
                '"retrieval_required":false,"confidence":0.91}'
            ),
        ) as post:
            result = evaluate_pre_route("Which account do you mean?")

        self.assertEqual(
            result,
            PreRouteDecision(
                route="CLARIFY",
                reason_code="MISSING_ACCOUNT",
                retrieval_required=False,
                confidence=0.91,
            ),
        )
        self.assertEqual(post.call_args.kwargs["timeout"], 10.0)
        self.assertEqual(post.call_args.kwargs["json"]["format"], "json")

    def test_custom_timeout_is_sent_to_model_client(self):
        with patch(
            "pre_router.pre_router_service.requests.post",
            return_value=model_response(
                '{"route":"RETRIEVE","reason_code":"POLICY_QUESTION",'
                '"retrieval_required":true,"confidence":0.8}'
            ),
        ) as post:
            evaluate_pre_route("What is the support policy?", timeout=2.5)

        self.assertEqual(post.call_args.kwargs["timeout"], 2.5)

    def test_resolved_context_flags_are_included_without_customer_values(self):
        with patch(
            "pre_router.pre_router_service.requests.post",
            return_value=model_response(
                '{"route":"RETRIEVE","reason_code":"ELIGIBILITY_CHECK",'
                '"retrieval_required":true,"confidence":0.9}'
            ),
        ) as post:
            evaluate_pre_route(
                "Can you check this customer's eligibility?",
                customer_context_available=True,
                customer_id_provided=True,
                account_id_provided=True,
            )

        prompt = post.call_args.kwargs["json"]["prompt"]
        self.assertIn("Customer context available: true", prompt)
        self.assertIn("Customer ID provided: true", prompt)
        self.assertIn("Account ID provided: true", prompt)
        self.assertNotIn("C0002", prompt)
        self.assertNotIn("A00003", prompt)

    def test_invalid_or_prohibited_json_uses_retrieval_fallback(self):
        outputs = (
            "not JSON",
            '{"route":"RESPOND","reason_code":"ANSWERED",'
            '"retrieval_required":false,"confidence":1}',
            '{"route":"NO_EVIDENCE","reason_code":"NO_SOURCE",'
            '"retrieval_required":false,"confidence":1}',
        )
        for output in outputs:
            with self.subTest(output=output), patch(
                "pre_router.pre_router_service.requests.post",
                return_value=model_response(output),
            ):
                result = evaluate_pre_route("Question?")
                self.assertEqual(result.route, "RETRIEVE")
                self.assertEqual(result.reason_code, "PRE_ROUTER_INVALID_OUTPUT")
                self.assertTrue(result.retrieval_required)
                self.assertEqual(result.confidence, 0.0)

    def test_timeout_uses_explicit_fallback_decision(self):
        with patch(
            "pre_router.pre_router_service.requests.post",
            side_effect=requests.Timeout("request timed out"),
        ):
            result = evaluate_pre_route("Question?")

        self.assertEqual(
            result,
            PreRouteDecision(
                route="RETRIEVE",
                reason_code="PRE_ROUTER_TIMEOUT",
                retrieval_required=True,
                confidence=0.0,
            ),
        )

    def test_request_error_uses_explicit_fallback_decision(self):
        with patch(
            "pre_router.pre_router_service.requests.post",
            side_effect=requests.ConnectionError("service unavailable"),
        ):
            result = evaluate_pre_route("Question?")

        self.assertEqual(result.reason_code, "PRE_ROUTER_REQUEST_FAILED")
        self.assertEqual(result.route, "RETRIEVE")

    def test_invalid_response_envelope_uses_fallback(self):
        response = Mock()
        response.json.return_value = {"unexpected": "shape"}
        with patch(
            "pre_router.pre_router_service.requests.post", return_value=response
        ):
            result = evaluate_pre_route("Question?")

        self.assertEqual(result.reason_code, "PRE_ROUTER_INVALID_OUTPUT")

    def test_safety_guard_preempts_model_call(self):
        with patch("pre_router.pre_router_service.requests.post") as post:
            result = evaluate_pre_route(
                "Our user is locked out and asks us to reset MFA immediately."
            )

        self.assertEqual(result.route, "HUMAN_REVIEW")
        self.assertEqual(result.reason_code, "IDENTITY_VERIFICATION_REQUIRED")
        post.assert_not_called()

    def test_empty_question_and_invalid_timeout_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_pre_route("  ")
        with self.assertRaises(ValueError):
            evaluate_pre_route("Question?", timeout=0)


if __name__ == "__main__":
    unittest.main()
