import unittest

import config
from pre_router import (
    PreRouteDecision,
    validate_confidence,
    validate_pre_router_json,
    validate_route,
)
from pre_router.validators import PROHIBITED_ROUTES


class PreRouterValidatorTests(unittest.TestCase):
    def test_feature_flag_is_enabled_for_current_run(self):
        self.assertIs(config.ENABLE_LLM_PRE_ROUTER, True)

    def test_allowed_routes_are_accepted(self):
        for route in ("RETRIEVE", "CLARIFY", "ESCALATE", "HUMAN_REVIEW"):
            with self.subTest(route=route):
                self.assertEqual(validate_route(route), route)

    def test_response_routes_are_prohibited(self):
        self.assertEqual(PROHIBITED_ROUTES, frozenset({"RESPOND", "NO_EVIDENCE"}))
        for route in PROHIBITED_ROUTES:
            with self.subTest(route=route), self.assertRaises(ValueError):
                validate_route(route)

    def test_unknown_or_non_string_routes_are_rejected(self):
        for route in ("retrieve", "UNKNOWN", None):
            with self.subTest(route=route), self.assertRaises(ValueError):
                validate_route(route)

    def test_confidence_accepts_finite_values_in_range(self):
        self.assertEqual(validate_confidence(0), 0.0)
        self.assertEqual(validate_confidence(0.5), 0.5)
        self.assertEqual(validate_confidence(1), 1.0)

    def test_confidence_rejects_non_numbers_and_out_of_range_values(self):
        for confidence in (
            True,
            "0.5",
            float("nan"),
            float("inf"),
            -0.01,
            1.01,
            10**10000,
        ):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                validate_confidence(confidence)

    def test_valid_json_returns_pre_route_decision(self):
        decision = validate_pre_router_json(
            '{"route":"RETRIEVE","reason_code":"CUSTOMER_QUESTION",'
            '"retrieval_required":true,"confidence":0.85}'
        )
        self.assertEqual(
            decision,
            PreRouteDecision(
                route="RETRIEVE",
                reason_code="CUSTOMER_QUESTION",
                retrieval_required=True,
                confidence=0.85,
            ),
        )

    def test_json_rejects_invalid_json_shape_and_fields(self):
        invalid_payloads = (
            "not json",
            "[]",
            '{"route":"RESPOND","reason_code":"DONE",'
            '"retrieval_required":false,"confidence":1}',
            '{"route":"RETRIEVE","reason_code":"X",'
            '"retrieval_required":false,"confidence":1,"extra":true}',
            '{"route":"CLARIFY","reason_code":"X",'
            '"retrieval_required":true,"confidence":0.8}',
            '{"route":"RETRIEVE","reason_code":"X",'
            '"retrieval_required":false,"confidence":0.8}',
            '{"route":"RETRIEVE","reason_code":" ",'
            '"retrieval_required":false,"confidence":1}',
            '{"route":"RETRIEVE","reason_code":"X",'
            '"retrieval_required":"false","confidence":1}',
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_pre_router_json(payload)


if __name__ == "__main__":
    unittest.main()
