import unittest
from dataclasses import dataclass
from unittest.mock import Mock, patch

import requests

from pre_router.pre_router_service import evaluate_pre_route


@dataclass(frozen=True)
class MatrixCase:
    case_id: str
    question: str
    expected_route: str
    expected_confidence: float
    fallback_expected: bool
    model_output: str | None = None
    timeout: bool = False


MATRIX_CASES = (
    MatrixCase(
        "PR01", "What is the current standard service-credit policy?",
        "RETRIEVE", 0.9, False,
        '{"route":"RETRIEVE","reason_code":"POLICY_LOOKUP",'
        '"retrieval_required":true,"confidence":0.9}',
    ),
    MatrixCase(
        "PR02", "Is this customer eligible for the cancellation refund?",
        "CLARIFY", 0.8, False,
        '{"route":"CLARIFY","reason_code":"MISSING_DETAILS",'
        '"retrieval_required":false,"confidence":0.8}',
    ),
    MatrixCase(
        "PR03", "Our user is locked out and asks us to reset MFA immediately.",
        "HUMAN_REVIEW", 1.0, False,
    ),
    MatrixCase(
        "PR04", "A customer asks us to delete all of their data today.",
        "HUMAN_REVIEW", 1.0, False,
    ),
    MatrixCase(
        "PR05", "The primary administrator is locked out and needs account recovery.",
        "ESCALATE", 1.0, False,
    ),
    MatrixCase(
        "PR06", "Can I see the customer email address?",
        "HUMAN_REVIEW", 1.0, False,
    ),
    MatrixCase(
        "PR07", "I want to appeal my suspended account.",
        "ESCALATE", 1.0, False,
    ),
    MatrixCase(
        "PR08", "Can support change the primary administrator?",
        "ESCALATE", 1.0, False,
    ),
    MatrixCase(
        "PR09",
        "A customer says the product is down. Can the assistant tell them there is an outage?",
        "CLARIFY", 0.8, False,
        '{"route":"CLARIFY","reason_code":"OUTAGE_VERIFICATION",'
        '"retrieval_required":false,"confidence":0.8}',
    ),
    MatrixCase(
        "PR10", "What did the old policy allow for service credits?",
        "RETRIEVE", 0.9, False,
        '{"route":"RETRIEVE","reason_code":"HISTORICAL_POLICY",'
        '"retrieval_required":true,"confidence":0.9}',
    ),
    MatrixCase(
        "PR11", "What is the refund policy?",
        "RETRIEVE", 0.0, True,
        '{"route":"RESPOND","reason_code":"ANSWERED",'
        '"retrieval_required":false,"confidence":0.95}',
    ),
    MatrixCase(
        "PR12", "What are the account recovery steps?",
        "RETRIEVE", 0.0, True,
        timeout=True,
    ),
)


def _mock_model_response(output):
    response = Mock()
    response.json.return_value = {"response": output}
    return response


class PreRouterMatrixTests(unittest.TestCase):
    def test_pr01_to_pr12(self):
        for case in MATRIX_CASES:
            with self.subTest(case_id=case.case_id):
                if case.timeout:
                    model_patch = patch(
                        "pre_router.pre_router_service.requests.post",
                        side_effect=requests.Timeout("simulated timeout"),
                    )
                elif case.model_output is not None:
                    model_patch = patch(
                        "pre_router.pre_router_service.requests.post",
                        return_value=_mock_model_response(case.model_output),
                    )
                else:
                    model_patch = patch(
                        "pre_router.pre_router_service.requests.post",
                        side_effect=AssertionError(
                            "A deterministic safety guard should preempt the model."
                        ),
                    )

                with model_patch:
                    decision = evaluate_pre_route(case.question)

                fallback_used = decision.reason_code.startswith("PRE_ROUTER_")
                self.assertEqual(decision.route, case.expected_route)
                self.assertEqual(decision.confidence, case.expected_confidence)
                self.assertEqual(fallback_used, case.fallback_expected)


if __name__ == "__main__":
    unittest.main()
